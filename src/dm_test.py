"""Section 8 — Diebold-Mariano tests, and a cost-assumption sweep.

DM asks whether a forecast ACCURACY difference is real. That is a
supporting result here, not a headline: this thesis argues accuracy is the
wrong criterion. The test that matters more is whether the COST saving
survives the assumptions it was built on.
"""

import numpy as np
import pandas as pd
from scipy import stats
from config import PROCESSED, REPORTS, SCOPE, SAFE_SHIFT, TEST_ORIGIN, TEST_END

TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"
KEY = ["item_id", "store_key"]


# ==================================================== Diebold-Mariano
def dm(e1, e2, h=28, power=1):
    """Diebold-Mariano with the Harvey-Leybourne-Newbold small-sample
    correction. Errors are serially correlated over the horizon, so the
    variance uses a Newey-West style sum of autocovariances up to h-1 —
    a plain t-test would overstate significance badly."""
    d = np.abs(e1) ** power - np.abs(e2) ** power
    T = len(d)
    dbar = d.mean()

    gamma0 = ((d - dbar) ** 2).mean()
    gammas = [((d[k:] - dbar) * (d[:-k] - dbar)).mean() for k in range(1, h)]
    v = (gamma0 + 2 * sum(gammas)) / T
    if v <= 0:
        return np.nan, np.nan

    stat = dbar / np.sqrt(v)
    # Harvey-Leybourne-Newbold correction for small samples
    corr = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat *= corr
    return stat, 2 * (1 - stats.t.cdf(abs(stat), df=T - 1))


fc = pd.read_parquet(PROCESSED / f"baselines_{SCOPE or 'ALL'}.parquet")
models = [c for c in fc.columns if c not in KEY + ["d", "sales", "price"]]
actual = fc["sales"].to_numpy()

print(f"=== Diebold-Mariano, MAE loss, {SCOPE} ===")
print("  positive statistic: the ROW model is WORSE than the column model\n")

best = min(models, key=lambda m: np.abs(actual - fc[m]).mean())
print(f"  most accurate by MAE: {best}\n")

rows = []
for m in models:
    if m == best:
        continue
    stat, p = dm(actual - fc[m], actual - fc[best])
    rows.append(dict(model=m, vs=best,
                     mae=np.abs(actual - fc[m]).mean(),
                     dm_stat=stat, p_value=p,
                     verdict="worse (p<0.05)" if p < 0.05 and stat > 0
                     else "better (p<0.05)" if p < 0.05
                     else "not distinguishable"))

t = pd.DataFrame(rows).sort_values("mae")
print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print(f"""
  NOTE. This tests forecast ACCURACY. The thesis argues accuracy is not the
  right criterion for an inventory decision — the same forecasts rank
  differently under WRMSSE, and differently again under replayed inventory
  cost. Report this beside the MASE table, not as a headline.
""")


# ============================== does the saving survive the assumptions?
print(f"\n=== does the cost saving survive the COST ASSUMPTIONS? ===")

from simulate_stock import (replay, series, D, P, n, dec_ix,
                            make_quantile_rule, make_cover_rule, CAP_RATE)

cs = pd.read_csv(REPORTS / "cost_sensitivity.csv")
if SCOPE is None:
    raise SystemExit(
        "dm_test.py's cost-scenario sweep is CATEGORY-SPECIFIC. Run it "
        "once per category with SCOPE set.")
cs = cs[(~cs["degenerate"]) & (cs["category"] == SCOPE)]

# five scenarios spanning the swept space, not just the median
scen = (cs.sort_values("critical_ratio")
          .iloc[[0, len(cs) // 4, len(cs) // 2, 3 * len(cs) // 4, -1]])

alphas = sorted(float(c[1:]) for c in
                pd.read_parquet(PROCESSED / f"target_stock_{TAG}.parquet").columns
                if c.startswith("q0."))

# replay each arm ONCE; cost is recomputed per scenario from the same ledger
led = {f"quantile @ {a:.3f}": replay(make_quantile_rule(a), "x") for a in alphas}
led.update({f"cover N={k}": replay(make_cover_rule(k), "x") for k in (1, 2, 3)})


def cost_under(ledger, cu, co):
    m = [r for r in ledger if TEST_ORIGIN <= r["day"] <= TEST_END]
    ix = [dec_ix[r["day"]] for r in m]
    lost = np.array([r["lost"] for r in m])
    held = np.array([r["closing"] for r in m])
    sold = np.array([r["sold"] for r in m])
    pr = P[:, ix].T
    cost = ((cu * pr * lost).sum() + (held * pr * CAP_RATE / 365).sum()
            + (co * P[:, ix[-1]] * m[-1]["closing"]).sum())
    fill = 1 - lost.sum() / (lost + sold).sum()
    return cost, fill


rows = []
for _, s in scen.iterrows():
    res = {k: cost_under(v, s["Cu"], s["Co"]) for k, v in led.items()}
    cov = {k: v for k, v in res.items() if k.startswith("cover")}
    base_k = min(cov, key=lambda k: cov[k][0])
    base_cost, base_fill = cov[base_k]

    ok = {k: v for k, v in res.items()
          if k.startswith("quantile") and v[1] >= base_fill}
    if not ok:
        rows.append(dict(CR=s["critical_ratio"], margin=s["margin"],
                         goodwill=s["goodwill"], best="none matches fill",
                         saving=np.nan))
        continue
    bk = min(ok, key=lambda k: ok[k][0])
    rows.append(dict(CR=s["critical_ratio"], margin=s["margin"],
                     goodwill=s["goodwill"], sell_through=s["sell_through"],
                     best=bk, baseline=base_k,
                     saving=100 * (1 - ok[bk][0] / base_cost),
                     fill=ok[bk][1], base_fill=base_fill))

r = pd.DataFrame(rows)
print(r.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

valid = r["saving"].dropna()
if len(valid):
    print(f"""
  saving across {len(valid)} cost scenarios: {valid.min():+.2f}% to {valid.max():+.2f}%
  mean {valid.mean():+.2f}%,  wins in {(valid > 0).sum()} of {len(valid)}

  This is the third independent robustness check: which series (bootstrap),
  which month (rolling origin), and now which cost assumptions.
""")

r.to_csv(REPORTS / f"assumption_robustness_{TAG}.csv", index=False)
print(f"saved -> {REPORTS / f'assumption_robustness_{TAG}.csv'}")