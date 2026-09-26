"""Level 1 — the weekly plan, with a DC that can run out.

Until now the DC has been bottomless. Real scarcity forces a rationing
decision: when every store cannot be served, who gets the stock?
"""

import numpy as np
import pandas as pd
from config import PROCESSED, REPORTS, SCOPE, TEST_ORIGIN, TEST_END, MARGIN_SWEEP
from simulate_stock import (replay, score, series, days, D, P, n, T,
                            DECISIONS, dec_ix, make_quantile_rule,
                            make_cover_rule, CU, CO)
from simulate_stock import cat_of

ALPHA = 0.95            # the defensible policy from the sweep
DC_COVER = 2            # weeks of cover the DC aims to hold
MARGIN = np.array([np.median(MARGIN_SWEEP[c]) for c in cat_of])


# =============================================== define the DCs
# One per state: 3 DCs serving 10 stores. Roughly how the real network
# works, and a better allocation problem than a single warehouse gives.
series["state"] = [s.split("::")[0] for s in series["store_key"]]
series["dc"] = "DC_" + series["state"]

print("distribution centres:")
print(series.groupby("dc")["store_key"].nunique().to_string())

# Each (item, dc) is one pool of stock that its stores compete for.
pool_key = series["item_id"].astype(str) + "|" + series["dc"]
pool_id, pool_ix = np.unique(pool_key, return_inverse=True)
n_pools = len(pool_id)
print(f"\npools (item x DC): {n_pools:,} across {n:,} store-series")

# Recent sell rate per store-series, used for both DC sizing and rationing.
def rate_at(t, window=28):
    return D[:, max(0, t - window):t + 1].mean(axis=1)


# =============================================== the DC constraint
def make_dc(scarcity, allocation, unknown_share=0.0, seed=0):
    """Returns a `constrain` function for replay().

    scarcity       1.0 = DC holds full cover, 0.5 = half. Creates shortage.
    allocation     'proportional' or 'profit_velocity'
    unknown_share  fraction of DC positions recorded as UNKNOWN (NaN)
    """
    rng = np.random.default_rng(seed)
    log = []

    def constrain(requested, t, k):
        # DC stock available this week, per pool
        rate = rate_at(t)
        pool_demand = np.bincount(pool_ix, weights=rate, minlength=n_pools)
        avail = pool_demand * 7 * DC_COVER * scarcity

        # RULE: unknown is not zero. A blank position means nobody counted
        # it, not that the shelf is empty. fillna(0) here would send the
        # system straight to the most expensive action available.
        if unknown_share > 0:
            unknown = rng.random(n_pools) < unknown_share
            avail = np.where(unknown, np.nan, avail)

        want = np.bincount(pool_ix, weights=requested, minlength=n_pools)

        shipped = requested.copy()
        short_pools = np.where(np.nan_to_num(want) > np.nan_to_num(avail, nan=np.inf))[0]

        for pj in short_pools:
            rows = np.where(pool_ix == pj)[0]
            pot = avail[pj]
            if np.isnan(pot):
                continue                       # UNKNOWN: routed to CHECK below
            if allocation == "proportional":
                # fair share: everyone gets the same fraction of what they asked
                shipped[rows] = requested[rows] * pot / want[pj]
            else:
                # profit velocity: sell rate x unit margin. Deliberately one
                # number — speed alone ignores what a unit earns, margin
                # alone sends stock somewhere that takes a year to shift it.
                pv = rate[rows] * P[rows, t] * MARGIN[rows]
                order = rows[np.argsort(-pv)]
                left = pot
                for r in order:
                    give = min(requested[r], left)
                    shipped[r], left = give, left - give
                    if left <= 0:
                        break

        # ---- routing: what happens to a request the DC cannot fill?
        nan_pools = np.isnan(avail)
        unmet = requested - shipped
        log.append(dict(
            day=days[t],
            requested=requested.sum(),
            shipped=shipped.sum(),
            short_pools=len(short_pools),
            check=float(requested[nan_pools[pool_ix]].sum()),   # UNKNOWN -> CHECK
            reorder=float(unmet[~nan_pools[pool_ix]].sum()),    # genuinely short
        ))
        return np.nan_to_num(shipped)

    constrain.log = log
    return constrain

if __name__ == "__main__":
    # =============================================== experiment 1: rationing
    print(f"\n=== allocation under scarcity (quantile @ {ALPHA}) ===")
    rule = make_quantile_rule(ALPHA)
    rows = []
    for sc in (1.0, 0.7, 0.5):
        for alloc in ("proportional", "profit_velocity"):
            c = make_dc(sc, alloc)
            r = score(replay(rule, "x", constrain=c), f"{alloc} @ scarcity {sc}")
            lg = pd.DataFrame(c.log)
            r["dc_fill"] = lg["shipped"].sum() / lg["requested"].sum()
            rows.append(r)

    t1 = pd.DataFrame(rows)
    base = t1[t1["policy"].str.startswith("proportional")].set_index("policy")["cost"]
    t1["vs_proportional"] = [
        100 * c / base[f"proportional @ scarcity {p.split()[-1]}"]
        for c, p in zip(t1["cost"], t1["policy"])
    ]
    print(t1[["policy", "cost", "fill_rate", "dc_fill", "vs_proportional"]]
        .to_string(index=False, float_format=lambda x: f"{x:,.3f}"))


    # =============================================== experiment 2: unknown != zero
    # A safeguard nobody has seen fire is a safeguard nobody should trust.
    print("\n=== 'unknown is not zero' — the safeguard, demonstrated ===")
    c = make_dc(0.7, "profit_velocity", unknown_share=0.15, seed=42)
    r = score(replay(rule, "x", constrain=c), "with 15% unknown DC positions")
    lg = pd.DataFrame(c.log)

    print(f"  units routed to CHECK    : {lg['check'].sum():>12,.0f}")
    print(f"  units routed to REORDER  : {lg['reorder'].sum():>12,.0f}")
    print(f"""
    Those CHECK units are requests against a DC position nobody counted.
    A fillna(0) would have declared the warehouse empty and sent every one
    of them to REORDER — a supplier order for goods that may be sitting on
    a shelf a mile away. Reordering is the most expensive action available
    and must never be reached by assumption.
    """)

    out_path = REPORTS / f"replenish_{SCOPE or 'ALL'}.csv"
    pd.concat([t1, pd.DataFrame([r])]).to_csv(out_path, index=False)
    print(f"saved -> {out_path}")