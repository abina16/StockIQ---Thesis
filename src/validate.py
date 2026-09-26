"""Section 8 — is any of this distinguishable from noise?

Every headline so far comes from ONE 28-day window. A saving without a
confidence interval is a saving that might be a lucky month.
"""

import numpy as np
import pandas as pd
from config import PROCESSED, REPORTS, SCOPE, SAFE_SHIFT, TEST_ORIGIN, TEST_END
from simulate_stock import (replay, score, series, D, P, n, dec_ix, CU, CO,
                            CAP_RATE, make_quantile_rule, make_cover_rule,
                            rule_oracle, targets_for)

TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"
rng = np.random.default_rng(42)
N_BOOT = 2000


def cost_per_series(led):
    """Same cost model as score(), but NOT aggregated. The bootstrap needs
    each series' own contribution."""
    m = [r for r in led if TEST_ORIGIN <= r["day"] <= TEST_END]
    ix = [dec_ix[r["day"]] for r in m]

    lost = np.array([r["lost"] for r in m])          # (days, series)
    held = np.array([r["closing"] for r in m])
    sold = np.array([r["sold"] for r in m])
    price = P[:, ix].T

    shortage = (CU * price * lost).sum(axis=0)
    capital = (held * price * CAP_RATE / 365).sum(axis=0)
    writedown = CO * P[:, ix[-1]] * m[-1]["closing"]

    return dict(cost=shortage + capital + writedown,
                lost=lost.sum(axis=0),
                demand=(lost + sold).sum(axis=0))


def bootstrap_saving(a, b, label_a, label_b):
    """Cluster bootstrap over SERIES. Days within a series are correlated —
    a busy product is busy all month — so resampling days would badly
    understate the uncertainty. Series are the independent unit."""
    saving = 100 * (1 - a["cost"].sum() / b["cost"].sum())

    draws = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = rng.integers(0, n, n)
        draws[i] = 100 * (1 - a["cost"][pick].sum() / b["cost"][pick].sum())

    lo, hi = np.percentile(draws, [2.5, 97.5])
    spans_zero = lo <= 0 <= hi

    print(f"\n  {label_a} vs {label_b}")
    print(f"    saving      {saving:+.2f}%")
    print(f"    95% CI      [{lo:+.2f}%, {hi:+.2f}%]   "
          f"({N_BOOT:,} series resamples)")
    verdict = ("SPANS ZERO — not distinguishable from no saving"
               if spans_zero else "excludes zero")
    print(f"    {verdict}")

    fa = 1 - a["lost"].sum() / a["demand"].sum()
    fb = 1 - b["lost"].sum() / b["demand"].sum()
    served = "and better served" if fa >= fb else "BUT SERVING LESS"
    print(f"    fill        {fa:.3f} vs {fb:.3f}   ({served})")

    return dict(comparison=f"{label_a} vs {label_b}", saving=saving,
                ci_lo=lo, ci_hi=hi, spans_zero=spans_zero,
                fill_a=fa, fill_b=fb)


# ============================================ the headline comparisons
print(f"=== bootstrap CI on the cost saving, {SCOPE} ===")
print(f"    {n:,} series, {N_BOOT:,} resamples, cluster bootstrap over series")

alphas = sorted(float(c[1:]) for c in
                pd.read_parquet(PROCESSED / f"target_stock_{TAG}.parquet").columns
                if c.startswith("q0."))

arms = {}
for a in alphas:
    arms[f"quantile @ {a:.3f}"] = cost_per_series(
        replay(make_quantile_rule(a), "x"))
for k in (1, 2, 3):
    arms[f"cover N={k}"] = cost_per_series(replay(make_cover_rule(k), "x"))

# Best cover rule: cheapest, no constraint — it is the baseline.
best_c = min((k for k in arms if k.startswith("cover")),
             key=lambda k: arms[k]["cost"].sum())

# Best quantile arm: the cheapest one that does not serve LESS than the
# baseline. Cheaper-but-worse-served is a trade-off, not a saving, and
# reporting it as a saving is the thing CLAUDE.md warns against.
base_fill = 1 - arms[best_c]["lost"].sum() / arms[best_c]["demand"].sum()
eligible = [k for k in arms if k.startswith("quantile")
            and (1 - arms[k]["lost"].sum() / arms[k]["demand"].sum()) >= base_fill]
if not eligible:
    print("\n  WARNING: no quantile arm matches the baseline fill rate. "
          "Falling back to cheapest — report as a TRADE-OFF, not a saving.")
    eligible = [k for k in arms if k.startswith("quantile")]
best_q = min(eligible, key=lambda k: arms[k]["cost"].sum())
print(f"\n  baseline fill {base_fill:.3f}; "
      f"{len(eligible)} quantile arm(s) match or beat it")

rows = [bootstrap_saving(arms[best_q], arms[best_c], best_q, best_c)]

# and the comparison that matters most: is the quantile policy
# distinguishable from ordering at the median?
if "quantile @ 0.500" in arms:
    rows.append(bootstrap_saving(arms[best_q], arms["quantile @ 0.500"],
                                 best_q, "quantile @ 0.500 (median)"))


# ============================================ how close are the alphas?
print("\n=== is the chosen service level distinguishable from its "
      "neighbours? ===")
ranked = sorted((k for k in arms if k.startswith("quantile")),
                key=lambda k: arms[k]["cost"].sum())
for other in [k for k in ranked if k != best_q][:2]:
    rows.append(bootstrap_saving(arms[best_q], arms[other], best_q, other))
t = pd.DataFrame(rows)
out = REPORTS / f"validation_{TAG}.csv"
t.to_csv(out, index=False)

print(f"""
--- WHAT THIS DOES AND DOES NOT ESTABLISH ---
It establishes that the saving is (or is not) robust to WHICH SERIES
happened to be in the panel.

It does NOT establish robustness to WHICH 28 DAYS were tested. Every arm
here walks the same single window, days {TEST_ORIGIN}-{TEST_END}. A saving
that survives this bootstrap could still be an artefact of one month.

That requires rolling-origin cross-validation — five origins, not one
window — which is the outstanding item in this section.

saved -> {out}
""")