#Verification. Run after any pipeline change.

import numpy as np
import pandas as pd
from config import (RAW, PROCESSED, SCOPE, N_DAYS, SAFE_SHIFT, TRAIN_END, VALID_END, TEST_END)

KEY = ["item_id", "store_key"]
passed = failed = 0

def check(name, condition, detail=""):
    global passed, failed
    ok = bool(condition)
    passed, failed = passed + ok, failed + (not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")

TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"
p = pd.read_parquet(PROCESSED / f"panel_{TAG}.parquet")
print(f"verifying panel_{TAG}.parquet  ({len(p):,} rows)\n")

#1. checks whether the total sales in the processed file matched with the orginal file.
d_cols = [f"d_{i}" for i in range(1, N_DAYS + 1)]
raw = pd.read_csv(RAW / "sales_train_evaluation.csv",
                  usecols=["cat_id"] + d_cols,
                  dtype={c: "int16" for c in d_cols})
if SCOPE:
    raw = raw[raw["cat_id"] == SCOPE]
check("units reconcile to raw CSV",
      int(p["sales"].sum()) == int(raw[d_cols].to_numpy().sum()),
      f"{int(p['sales'].sum()):,}")

#2. Checks the row count. Every product series has one row for every day
n_series = p.groupby(KEY, observed=True).ngroups
check("rows == series x days", len(p) == n_series * N_DAYS,
      f"{n_series:,} x {N_DAYS}")

#3. check key uniqueness
check("no duplicate item/store/day", not p.duplicated(KEY + ["d"]).any())

#4. checks whether it contains every day from 1 to n_days instead of days with recorded sales
days = np.sort(p["d"].unique())
check("day grid complete 1..N",
      len(days) == N_DAYS and days[0] == 1 and days[-1] == N_DAYS)

#5. checks once a product becomes active it should remain active
flips = p.groupby(KEY, observed=True)["in_life"].apply(
    lambda s: (s.diff() == -1).any())
check("in_life never switches back off", not flips.any())

#6. Confirms that there was no sales before the products first recorded price
check("no pre-launch sales", p.loc[p["in_life"] == 0, "sales"].sum() == 0)

#7. Confirms that sales value is either 0 or positive
check("no negative sales", (p["sales"] >= 0).all())

#8. checks item_id and store_key are categorical
check("ids still categorical",
      str(p["item_id"].dtype) == "category"
      and str(p["store_key"].dtype) == "category")


# Selecting the series that actually sells
live = p[p["in_life"] == 1]
busiest = live.groupby(KEY, observed=True)["sales"].sum().idxmax()
one = live[(live["item_id"] == busiest[0])
           & (live["store_key"] == busiest[1])].sort_values("d").reset_index(drop=True)
t = min(500, len(one) - 1)
print(f"\n  (feature checks use {busiest[0]} @ {busiest[1]}, row {t})")

#9.the stored value matches the window
lo = t - SAFE_SHIFT - 6
hi = t - SAFE_SHIFT + 1
manual = one["sales"].iloc[lo:hi].mean()
check("roll_mean_7 window is correct",
      np.isclose(manual, one["roll_mean_7"].iloc[t]) and manual > 0,
      f"manual {manual:.4f} vs stored {one['roll_mean_7'].iloc[t]:.4f}")

#10. to confirm back that the shift is there
naive_win = one["sales"].iloc[t - 6:t + 1].mean()
check("shift actually changes the answer",
      not np.isclose(manual, naive_win),
      f"shifted {manual:.4f} vs unshifted {naive_win:.4f}")

#11.SAFE_SHIFT rows back
lag_col = f"lag_{SAFE_SHIFT}"
check(f"{lag_col} reads exactly {SAFE_SHIFT} rows back",
      np.isclose(one[lag_col].iloc[t], one["sales"].iloc[t - SAFE_SHIFT]),
      f"{one[lag_col].iloc[t]:.1f} vs {one['sales'].iloc[t - SAFE_SHIFT]:.1f}")

#12. checks no lag reads its own row and asserts all are >=SAFE_SHIFT
lags = [int(c.split("_")[1]) for c in p.columns
        if c.startswith("lag_") and c.split("_")[1].isdigit()]
check("all lags >= SAFE_SHIFT", all(l >= SAFE_SHIFT for l in lags),
      f"lags {sorted(lags)}, SAFE_SHIFT {SAFE_SHIFT}")

#13. days_since_sale can never be zero, because then it means it was sold today
check("days_since_sale >= 1", p["days_since_sale"].min() >= 1,
      f"min {p['days_since_sale'].min():.0f}")


#14. Check the splits
b = p.groupby("split", observed=True)["d"].agg(["min", "max"])
ok = (b.loc["train", "max"] == TRAIN_END
      and b.loc["valid", "min"] == TRAIN_END + 1
      and b.loc["valid", "max"] == VALID_END
      and b.loc["test", "min"] == VALID_END + 1
      and b.loc["test", "max"] == TEST_END)
check("split boundaries match config", ok,
      f"train..{b.loc['train','max']}, valid {b.loc['valid','min']}-"
      f"{b.loc['valid','max']}, test {b.loc['test','min']}-{b.loc['test','max']}")

print(f"\n{passed} passed, {failed} failed")
if failed:
    raise SystemExit(1)