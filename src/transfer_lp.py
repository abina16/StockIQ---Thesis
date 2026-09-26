"""Level 2 — store-to-store redistribution. THREE arms.

All three arms are BILLED identically by transfer_cost(): handling per
unit plus a fixed charge per van run actually used. They differ only in
what the rule KNOWS when it decides.

  greedy           decides as if each product must justify its own van
  plain LP         same assumption, solved to optimality
  consolidated LP  knows products share a van, solved to optimality

greedy -> plain LP    isolates OPTIMISATION QUALITY
plain LP -> consol.   isolates WHAT IT IS WORTH TO KNOW ABOUT SHARING

The first two are billed for vans they never accounted for, which is the
point: an arm that ignores a real cost when deciding still pays it.
"""

import numpy as np
import pandas as pd
import pulp
from config import REPORTS, SCOPE
from simulate_stock import (replay, score, series, D, P, n,
                            make_quantile_rule, CU, CO)
from replenish import make_dc, rate_at

ALPHA = 0.95
SCARCITY = 0.5
KEEP_WEEKS = 1.0        # cover a donor keeps for itself before giving

# A van running CA_1 -> CA_3 costs the same whether it carries one SKU or
# forty. That fixed charge is the entire point of the third arm.
VAN_COST = 40.0         # per store pair, per week
HANDLE = 0.15           # per unit, both ends
# A transferred unit earns Cu only if it SELLS, and costs Co if it does not.
# At a high service level the marginal unit probably will not sell, so its
# expected value is well below Cu. Without this the LP sees every extra unit
# as pure profit once the van is paid for, and gorges.
P_SELL = 0.5            # probability a marginal transferred unit sells
def unit_value(i, price):
    """Expected value of moving one unit INTO row i, net of handling.
    Cu and Co are per-series now: a unit of food and a unit of craft
    supplies are worth different amounts when they sell, and cost
    different amounts when they do not."""
    return P_SELL * CU[i] * price - (1 - P_SELL) * CO[i] * price - HANDLE
EPS = 1e-6

# ---- geography: transfers happen WITHIN a DC (same state)
store_of = series["store_key"].astype(str).to_numpy()
item_of = series["item_id"].astype(str).to_numpy()
dc_of = np.array(["DC_" + s.split("::")[0] for s in store_of])

DCS = sorted(set(dc_of))
STORES = {dc: sorted(set(store_of[dc_of == dc])) for dc in DCS}
PAIRS = {dc: [(a, b) for a in STORES[dc] for b in STORES[dc] if a != b]
         for dc in DCS}
ITEMS = {dc: sorted(set(item_of[dc_of == dc])) for dc in DCS}
row_of = {(item_of[i], store_of[i]): i for i in range(n)}

print("transfer pairs per DC:", {dc: len(v) for dc, v in PAIRS.items()})


def surplus_and_need(on_hand, unmet, t):
    """Who can give, who needs. Shared by all three arms, so the arms differ
    only in what they DO with this — never in what they see."""
    keep = rate_at(t) * 7 * KEEP_WEEKS
    return np.maximum(on_hand - keep, 0.0), unmet.copy()


def active(surplus, need, rows):
    """Is there anything to do for this item in this DC?"""
    return (max(need[r] for r in rows) > EPS
            and max(surplus[r] for r in rows) > EPS)


# ==========================================================================
def make_greedy():
    """Each product move must justify its OWN fixed charge."""
    def redistribute(on_hand, unmet, t, k):
        give, get = np.zeros(n), np.zeros(n)
        surplus, need = surplus_and_need(on_hand, unmet, t)

        for dc in DCS:
            for it in ITEMS[dc]:
                rows = [row_of[(it, s)] for s in STORES[dc]]
                if not active(surplus, need, rows):
                    continue

                for r in sorted(rows, key=lambda x: -need[x]):
                    for dn in sorted(rows, key=lambda x: -surplus[x]):
                        if dn == r:
                            continue
                        qty = min(need[r], surplus[dn])
                        if qty <= EPS:
                            continue
                        if unit_value(r, P[r, t]) * qty <= VAN_COST:
                            continue             # not worth its own van
                        give[dn] += qty
                        get[r] += qty
                        surplus[dn] -= qty
                        need[r] -= qty
        return give, get
    return redistribute


# ==========================================================================
def _solve(prob):
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    return pulp.LpStatus[prob.status] == "Optimal"


def _take(v):
    """Solver values carry float dust. Floor to a safe quantity so a rule
    can never claim to move stock a store does not hold."""
    q = v.value() or 0.0
    return q if q > EPS else 0.0


def make_plain_lp():
    """EXACTLY greedy's problem — fixed charge per product move — solved to
    optimality. The problem decomposes by item, so this is many small MIPs
    rather than one large one."""
    def redistribute(on_hand, unmet, t, k):
        give, get = np.zeros(n), np.zeros(n)
        surplus, need = surplus_and_need(on_hand, unmet, t)

        for dc in DCS:
            for it in ITEMS[dc]:
                rows = {s: row_of[(it, s)] for s in STORES[dc]}
                if not active(surplus, need, list(rows.values())):
                    continue

                prob = pulp.LpProblem("plain", pulp.LpMaximize)
                x, y = {}, {}
                for a, b in PAIRS[dc]:
                    cap = min(surplus[rows[a]], need[rows[b]])
                    if cap <= EPS:
                        continue
                    x[a, b] = pulp.LpVariable(f"x_{a}_{b}", 0, cap)
                    y[a, b] = pulp.LpVariable(f"y_{a}_{b}", cat="Binary")
                    prob += x[a, b] <= cap * y[a, b]
                if not x:
                    continue

                prob += pulp.lpSum(
                    unit_value(rows[b], P[rows[b], t]) * x[a, b]
                    - VAN_COST * y[a, b] for a, b in x)

                for s in STORES[dc]:
                    out = [x[a, b] for a, b in x if a == s]
                    inn = [x[a, b] for a, b in x if b == s]
                    if out:
                        prob += pulp.lpSum(out) <= surplus[rows[s]]
                    if inn:
                        prob += pulp.lpSum(inn) <= need[rows[s]]

                if _solve(prob):
                    for (a, b), v in x.items():
                        q = _take(v)
                        if q:
                            give[rows[a]] += q
                            get[rows[b]] += q
                            surplus[rows[a]] -= q
                            need[rows[b]] -= q

        return np.minimum(give, on_hand), get
    return redistribute


def make_consolidated_lp():
    """The SAME optimisation, ONE rule changed: the fixed charge sits on the
    VAN, not the product. Forty products each marginal alone are collectively
    obvious once they share a run. No product-by-product rule can see that,
    because it never looks at the store pair as a whole."""
    def redistribute(on_hand, unmet, t, k):
        give, get = np.zeros(n), np.zeros(n)
        surplus, need = surplus_and_need(on_hand, unmet, t)

        for dc in DCS:
            prob = pulp.LpProblem("consol", pulp.LpMaximize)
            y = {p: pulp.LpVariable(f"van_{p[0]}_{p[1]}", cat="Binary")
                 for p in PAIRS[dc]}
            x, used_items = {}, []

            for it in ITEMS[dc]:
                rows = {s: row_of[(it, s)] for s in STORES[dc]}
                if not active(surplus, need, list(rows.values())):
                    continue
                used_items.append(it)
                for a, b in PAIRS[dc]:
                    cap = min(surplus[rows[a]], need[rows[b]])
                    if cap <= EPS:
                        continue
                    v = pulp.LpVariable(f"x_{it}_{a}_{b}", 0, cap)
                    x[it, a, b] = v
                    prob += v <= cap * y[a, b]   # nothing rides without a van

            if not x:
                continue

            prob += (pulp.lpSum(unit_value(row_of[(it, b)],
                                           P[row_of[(it, b)], t]) * v
                                for (it, a, b), v in x.items())
                     - VAN_COST * pulp.lpSum(y.values()))

            for it in used_items:
                for s in STORES[dc]:
                    r = row_of[(it, s)]
                    out = [v for (i2, a, b), v in x.items()
                           if i2 == it and a == s]
                    inn = [v for (i2, a, b), v in x.items()
                           if i2 == it and b == s]
                    if out:
                        prob += pulp.lpSum(out) <= surplus[r]
                    if inn:
                        prob += pulp.lpSum(inn) <= need[r]

            if _solve(prob):
                for (it, a, b), v in x.items():
                    q = _take(v)
                    if q:
                        give[row_of[(it, a)]] += q
                        get[row_of[(it, b)]] += q

        return np.minimum(give, on_hand), get
    return redistribute



# ==========================================================================
def transfer_cost(led):
    """Fixed charge per VAN RUN actually used, plus handling per unit.
    Every arm is BILLED the same way — they differ in what they decide."""
    units = vans = 0.0
    for r in led:
        mv = r["moves"]
        if not np.any(np.abs(mv) > EPS):
            continue
        units += np.abs(mv).sum() / 2
        senders = set(store_of[mv < -EPS])
        receivers = set(store_of[mv > EPS])
        vans += sum(1 for a in senders for b in receivers
                    if a != b and a.split("::")[0] == b.split("::")[0])
    return vans * VAN_COST + units * HANDLE, units, vans


if __name__ == "__main__":
    rule = make_quantile_rule(ALPHA)
    arms = [(None, "no transfers"),
            (make_greedy(), "greedy (charge per PRODUCT)"),
            (make_plain_lp(), "plain LP (charge per PRODUCT, optimal)"),
            (make_consolidated_lp(), "consolidated LP (charge per VAN)")]

    print(f"\n=== Level 2, DC scarcity {SCARCITY}, "
          f"van ${VAN_COST:.0f} + ${HANDLE:.2f}/unit ===")

    rows = []
    for rd, label in arms:
        led = replay(rule, label,
                     constrain=make_dc(SCARCITY, "profit_velocity"),
                     redistribute=rd)
        r = score(led, label)
        tc, units, vans = transfer_cost(led)
        r["transfer_cost"], r["units_moved"], r["van_runs"] = tc, units, vans
        r["cost"] += tc
        rows.append(r)
        print(f"  done: {label}")

    t = pd.DataFrame(rows)
    t["cost_index"] = 100 * t["cost"] / t.loc[0, "cost"]
    print()
    print(t[["policy", "cost", "shortage", "transfer_cost", "units_moved",
             "van_runs", "fill_rate", "cost_index"]]
          .to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    g, pl, cl = t.loc[1, "cost"], t.loc[2, "cost"], t.loc[3, "cost"]
    print(f"""
--- DECOMPOSING THE GAIN ---
  greedy -> plain LP  : {100*(g-pl)/g:+.2f}%   attributable to OPTIMISATION
  plain LP -> consol. : {100*(pl-cl)/pl:+.2f}%   attributable to THE VAN RULE

If the second dwarfs the first, the finding is a modelling insight about a
business rule, NOT a claim that LP beats greedy. Stating it the other way
round would be wrong and easy to attack.
""")

    out = REPORTS / f"transfers_3arm_{SCOPE or 'ALL'}.csv"
    t.to_csv(out, index=False)
    print(f"saved -> {out}")