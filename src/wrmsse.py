import numpy as np
import pandas as pd
from config import (PROCESSED, SCOPE, TEST_ORIGIN, TEST_END, TRAIN_END,
                    SAFE_SHIFT)
from metrics import KEY

TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"
p = pd.read_parquet(PROCESSED / f"panel_{TAG}.parquet")
preds = pd.read_parquet(PROCESSED / f"baselines_{SCOPE or 'ALL'}.parquet")

hist = p[(p["d"] < TEST_ORIGIN) & (p["in_life"] == 1)].sort_values(KEY + ["d"])
ev = p[(p["d"] >= TEST_ORIGIN) & (p["d"] <= TEST_END)
       & (p["in_life"] == 1)].copy()

d2 = hist.groupby(KEY, observed=True)["sales"].diff() ** 2
denom = d2.groupby([hist["item_id"], hist["store_key"]], observed=True).mean()
denom = denom.rename("denom").reset_index()

w_win = hist[hist["d"] > TEST_ORIGIN - 29]
w = (w_win["sales"] * w_win["price"]).groupby(
    [w_win["item_id"], w_win["store_key"]], observed=True).sum()
w = (w / w.sum()).rename("w").reset_index()
print(f"weights: {(w['w'] == 0).sum():,} series carry zero weight "
      f"(no dollar sales in the final 28 training days)")


def wrmsse(pred_col, name):
    e = ev.copy()
    e["pred"] = pred_col
    e["se"] = (e["sales"] - e["pred"]) ** 2
    mse = e.groupby(KEY, observed=True)["se"].mean().rename("mse").reset_index()

    t = mse.merge(denom, on=KEY).merge(w, on=KEY)
    t = t[(t["denom"] > 0) & t["denom"].notna()]
    t["rmsse"] = np.sqrt(t["mse"] / t["denom"])
    t["w"] = t["w"] / t["w"].sum()          
    return {"model": name,
            "WRMSSE": (t["w"] * t["rmsse"]).sum(),
            "RMSSE_unweighted": t["rmsse"].mean(),
            "n": len(t)}


rows = [wrmsse(preds[c].to_numpy(), c)
        for c in preds.columns if c not in KEY + ["d", "sales", "price"]]
print("\n=== level 12 only (product x store) ===")
print(pd.DataFrame(rows).sort_values("WRMSSE")
      .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print(f"""
--- READ BEFORE QUOTING ---
1. LEVEL 12 ONLY. Published overall WRMSSE aggregates 12 levels and is much
   lower. Compare only against the level-12 column of Table 2 in Makridakis,
   Spiliotis and Assimakopoulos (2022), where top-50 teams sit near 0.87-0.90.
2. {SCOPE or 'ALL'} ONLY. Weights are renormalised within this subset.
3. WINDOW. Days {TEST_ORIGIN}-{TEST_END} were M5's VALIDATION phase (public
   leaderboard). Published figures are the final phase, days 1942-1969.
   Public and private scores diverged substantially for many teams.
""")