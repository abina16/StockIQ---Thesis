"""Level 3 — DC excess deployment and dead stock.

The opening DC position is what a buyer committed against LAST YEAR's
demand for the same weeks. Where demand has since collapsed, an overhang
appears; where it grew, the DC runs short. Both come from real data.
"""

import numpy as np
import pandas as pd
from config import (PROCESSED, REPORTS, SCOPE, SAFE_SHIFT, TEST_ORIGIN,
                    TEST_END, MARGIN_SWEEP, DC_COVER_WEEKS, DC_COVER_SWEEP,
                    BUY_MULTIPLE, STORE_CAP_WEEKS, SHIP_FLOOR)
from simulate_stock import (series, D, P, n, days, cat_of, CU, CO, WARM_START)
from replenish import rate_at

KEY = ["item_id", "store_key"]
TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"

# ---- pools: one stock position per (item, DC)
dc_of = np.array(["DC_" + s.split("::")[0]
                  for s in series["store_key"].astype(str)])
item_of = series["item_id"].astype(str).to_numpy()
pool_key = np.char.add(np.char.add(item_of, "|"), dc_of)
pool_id, pool_ix = np.unique(pool_key, return_inverse=True)
n_pools = len(pool_id)
pool_cat = np.array([c.split("|")[0].split("_")[0] for c in pool_id])

MARGIN = np.array([np.median(MARGIN_SWEEP[c]) for c in cat_of])
price_now = P[:, -1]

print(f"pools (item x DC): {n_pools:,} across {n:,} store-series")


# ============================================ the opening DC position
# Same 8 weeks, one year earlier. 364 days back so the weekdays line up.
_LAST_YEAR = None


def dc_opening(multiple):
    """What the buyer committed, against last year's demand.

    Cached: the sweep calls this nine times and only the multiplier
    changes, so re-reading a 59m-row parquet each time is pure waste.
    """
    global _LAST_YEAR
    if _LAST_YEAR is None:
        panel = pd.read_parquet(PROCESSED / f"panel_{TAG}.parquet",
                                columns=KEY + ["d", "sales"])
        lo, hi = WARM_START - 364, TEST_END - 364
        ly = panel[(panel["d"] >= lo) & (panel["d"] <= hi)]
        ly = (ly.groupby(KEY, observed=True)["sales"].sum()
                .rename("ly").reset_index())
        ly = series.merge(ly, on=KEY, how="left")["ly"].fillna(0).to_numpy()
        _LAST_YEAR = np.bincount(pool_ix, weights=ly, minlength=n_pools)
    return _LAST_YEAR * multiple


# ============================================ what is excess?
def analyse(multiple, cover_mult):
    """Roll the DC forward through the test window, then measure what is
    left against CURRENT demand."""
    opening = dc_opening(multiple)

    # The DC ships to its stores across the window. Depletion is the real
    # store demand it could cover.
    shipped = np.bincount(
        pool_ix,
        weights=D[:, [i for i, d in enumerate(days)
                      if TEST_ORIGIN <= d <= TEST_END]].sum(axis=1),
        minlength=n_pools)
    closing = np.maximum(opening - shipped, 0)

    # ---- demand rate, measured THREE ways. A write-off claim gets attacked
    # on exactly one point: that the rate was measured in a seasonal trough.
    t_last = len(days) - 1
    recent = np.bincount(pool_ix, weights=rate_at(t_last, 28), minlength=n_pools)
    annual = np.bincount(pool_ix, weights=rate_at(t_last, 364), minlength=n_pools)
    generous = np.maximum(recent, annual)      # the conservative estimate

    target_w = np.array([DC_COVER_WEEKS[c] for c in pool_cat]) * cover_mult

    out = {}
    for name, rate in (("recent", recent), ("annual", annual),
                       ("max_of_both", generous)):
        weekly = rate * 7
        with np.errstate(divide="ignore", invalid="ignore"):
            cover = np.where(weekly > 1e-9, closing / weekly, np.inf)
        excess = np.where(cover > target_w,
                          np.maximum(closing - target_w * weekly, 0), 0)
        dead = (weekly < 1e-9) | (cover > 52)     # over a year of cover
        out[name] = dict(cover=cover, excess=excess, dead=dead,
                         weekly=weekly, closing=closing)
    return out


# ============================================ profit velocity per store
def profit_velocity(t):
    """Weekly sell-through rate x unit margin. Deliberately ONE number:
    speed alone ignores what a unit earns; margin alone sends stock
    somewhere that takes a year to shift it."""
    return rate_at(t) * 7 * price_now * MARGIN


# ============================================ allocate the excess
def deploy(excess_by_pool, t):
    """Push DC excess out to the stores that can actually sell it."""
    pv = profit_velocity(t)
    rate = rate_at(t)
    cap = rate * 7 * STORE_CAP_WEEKS          # a quarter's own cover, no more

    sent = np.zeros(n)
    marked_down = 0.0

    for pj in np.where(excess_by_pool > 0)[0]:
        pot = excess_by_pool[pj]
        rows = np.where(pool_ix == pj)[0]
        for r in rows[np.argsort(-pv[rows])]:
            room = max(cap[r] - 0, 0)
            give = min(pot, room)
            if give < SHIP_FLOOR:             # below the floor, a van is
                continue                       # not worth running
            sent[r] += give
            pot -= give
            if pot <= 0:
                break
        marked_down += pot                     # nowhere sensible left to send
    return sent, marked_down


# ============================================ report
t_last = len(days) - 1
rows = []
for mult in BUY_MULTIPLE:
    for cm in DC_COVER_SWEEP:
        a = analyse(mult, cm)
        for basis, r in a.items():
            sent, md = deploy(r["excess"], t_last)
            rows.append(dict(
                buy_multiple=mult, cover_mult=cm, demand_basis=basis,
                dc_units=r["closing"].sum(),
                excess_units=r["excess"].sum(),
                excess_share=r["excess"].sum() / max(r["closing"].sum(), 1),
                deployed=sent.sum(),
                markdown=md,
                dead_pools=int(r["dead"].sum()),
                dead_units=float(r["closing"][r["dead"]].sum()),
                dead_value=float((r["closing"] * np.bincount(
                    pool_ix, weights=price_now, minlength=n_pools)
                    / np.maximum(np.bincount(pool_ix, minlength=n_pools), 1)
                )[r["dead"]].sum()),
            ))

t = pd.DataFrame(rows)

print("\n=== excess and dead stock, by assumption ===")
print(t.to_string(index=False, float_format=lambda x: f"{x:,.1f}"))

print("\n=== THE SEASONALITY ROBUSTNESS SWEEP ===")
print("A write-off claim is attacked on exactly one point: that the demand")
print("rate was measured in a seasonal trough. Measured three ways:\n")
piv = t.pivot_table(index=["buy_multiple", "cover_mult"],
                    columns="demand_basis",
                    values=["dead_units", "dead_value"])
print(piv.to_string(float_format=lambda x: f"{x:,.0f}"))

base = t[(t["buy_multiple"] == 1.5) & (t["cover_mult"] == 1.0)]
if len(base):
    lo = base["dead_value"].min()
    hi = base["dead_value"].max()
    print(f"\n  At buy x1.5, target cover x1.0, the dead-stock claim ranges")
    print(f"  ${lo:,.0f} to ${hi:,.0f} depending on how demand is measured.")
    print(f"  Report the RANGE. The 'max_of_both' figure is the defensible one.")

out = REPORTS / f"excess_{TAG}.csv"
t.to_csv(out, index=False)
print(f"\nsaved -> {out}")