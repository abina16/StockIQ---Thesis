
"""Time split, demand classification, and the evaluation panel.

Classification is computed on TRAINING rows only. Computing it on the full
series would let the test period influence the label, and then the label
influences model choice — the test set selecting itself, which cost a MASE
of 1.83 in a previous build.
"""

import numpy as np
import pandas as pd
from config import (PROCESSED, SCOPE, ADI_CUT, CV2_CUT, MIN_TRAIN_DAYS,
                    TRAIN_END, VALID_END, TEST_END, SAFE_SHIFT)

KEY = ["item_id", "store_key"]

p = pd.read_parquet(PROCESSED / f"features_{SCOPE or 'ALL'}_s{SAFE_SHIFT}.parquet")
print(f"loaded {len(p):,} rows")

p["split"] = np.select(
    [p["d"] <= TRAIN_END, p["d"] <= VALID_END],
    ["train", "valid"], default="test",
)
p["split"] = p["split"].astype("category")

print("\nrows by split (in-life only):")
print(p[p["in_life"] == 1].groupby("split", observed=True).size())


# ================================================== demand classification
# Training rows only, in-life only.
tr = p[(p["split"] == "train") & (p["in_life"] == 1)]

g = tr.groupby(KEY, observed=True)["sales"]
stats = pd.DataFrame({
    "n_days": g.size(),
    "n_sales": g.apply(lambda s: (s > 0).sum()),
})

# ADI: average gap between demand events. 4.0 means it sells about once
# every four days.
stats["adi"] = stats["n_days"] / stats["n_sales"].replace(0, np.nan)

# CV2: how variable the demand SIZES are, counting only days it sold.
# Needs at least two sale events to have a spread at all.
nz = tr[tr["sales"] > 0].groupby(KEY, observed=True)["sales"]
sizes = pd.DataFrame({"mean": nz.mean(), "std": nz.std(ddof=1)})
stats["cv2"] = (sizes["std"] / sizes["mean"]) ** 2

stats = stats.reset_index()

# Be explicit about what cannot be classified rather than quietly binning it.
stats["classifiable"] = (
    (stats["n_days"] >= MIN_TRAIN_DAYS)
    & (stats["n_sales"] >= 2)
    & stats["cv2"].notna()
)
n_bad = (~stats["classifiable"]).sum()
print(f"\nseries: {len(stats):,}   unclassifiable: {n_bad:,}")
if n_bad:
    print(f"  never sold in train      : {(stats['n_sales'] == 0).sum():,}")
    print(f"  sold once only           : {(stats['n_sales'] == 1).sum():,}")
    print(f"  under {MIN_TRAIN_DAYS} in-life days   : "
          f"{(stats['n_days'] < MIN_TRAIN_DAYS).sum():,}")


# ---- classic SBC classes: fixed thresholds, comparable to the literature
def sbc(r):
    if not r["classifiable"]:
        return "unclassified"
    slow = r["adi"] >= ADI_CUT
    lumpy = r["cv2"] >= CV2_CUT
    if slow and lumpy:
        return "lumpy"
    if slow:
        return "intermittent"
    if lumpy:
        return "erratic"
    return "smooth"


stats["demand_class"] = stats.apply(sbc, axis=1).astype("category")

# ---- empirical classes: median split on each axis, four equal-ish groups.
# A REPORTING LENS ONLY. Boundaries come from this dataset, so they are not
# a stable property — never use them to select a model.
ok = stats["classifiable"]
adi_med = stats.loc[ok, "adi"].median()
cv2_med = stats.loc[ok, "cv2"].median()

stats["demand_group"] = "unclassified"
stats.loc[ok, "demand_group"] = np.where(
    stats.loc[ok, "adi"] >= adi_med,
    np.where(stats.loc[ok, "cv2"] >= cv2_med, "sparse_variable", "sparse_steady"),
    np.where(stats.loc[ok, "cv2"] >= cv2_med, "dense_variable", "dense_steady"),
)
stats["demand_group"] = stats["demand_group"].astype("category")


# --------------------------------------------------------------- report
print(f"\nADI    median {adi_med:.2f}   "
      f"[{stats.loc[ok,'adi'].min():.2f} .. {stats.loc[ok,'adi'].max():.2f}]")
print(f"CV2    median {cv2_med:.2f}   "
      f"[{stats.loc[ok,'cv2'].min():.2f} .. {stats.loc[ok,'cv2'].max():.2f}]")
print(f"cutoffs: ADI {ADI_CUT}, CV2 {CV2_CUT}")

for col in ("demand_class", "demand_group"):
    print(f"\n{col}:")
    c = stats[col].value_counts()
    for name, n in c.items():
        print(f"  {name:16} {n:6,}  ({n/len(stats):5.1%})")


# ------------------------------------------------- attach and save
p = p.merge(stats[KEY + ["demand_class", "demand_group", "adi", "cv2"]],
            on=KEY, how="left")

TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"
p.to_parquet(PROCESSED / f"panel_{TAG}.parquet", index=False)

# The evaluation panel: test-window rows that were genuinely in life.
# in_life comes from the first PRICE, never from the first sale — so this
# window does not select itself.
ev = p[(p["split"] == "test") & (p["in_life"] == 1)]
ev.to_parquet(PROCESSED / f"panel_eval_{TAG}.parquet", index=False)

print(f"\neval panel: {len(ev):,} rows, "
      f"{ev.groupby(KEY, observed=True).ngroups:,} series")
print(f"  selling rate in eval window: {(ev['sales'] > 0).mean():.1%}")

# Leak-4 tripwire: the eval window must not be busier than the days
# immediately before it. A big jump means the window selected itself.
prior = p[(p["d"] > TRAIN_END - 28) & (p["d"] <= TRAIN_END) & (p["in_life"] == 1)]
print(f"  selling rate, 28 days before train end: {(prior['sales'] > 0).mean():.1%}")