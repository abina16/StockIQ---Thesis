"""Level 4 — DC purchasing.

THE HORIZON TRAP, which cost a double-buy in a previous build:

  Lead time SHIFTS the exposure window; it does not lengthen it. An order
  placed now and arriving in 8 weeks only has to cover until the NEXT order
  arrives — one review interval. The 8 weeks in transit are covered by the
  order placed before it.

  For (s,S) both facts hold at once: the order-up-to LEVEL S covers
  lead + review, because that is how long the inventory POSITION is
  exposed; the order QUANTITY is S minus the position, and the position
  includes stock already sailing. Subtract the pipeline or you re-order
  goods already on a ship.
"""

import numpy as np
import pandas as pd
from config import (PROCESSED, REPORTS, SCOPE, SAFE_SHIFT, TEST_END,
                    BUY_START, BUY_REVIEW, SUPPLY, ORDER_MULTIPLE, SAFETY_Z,
                    MARGIN_SWEEP,BUY_WARM)

KEY = ["item_id", "store_key"]
TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"
# Lead times, policy and economics all differ by category, so this stage
# CANNOT run at SCOPE = None — it would silently apply HOBBIES economics
# to food. Refuse rather than lie.
if SCOPE is None:
    raise SystemExit(
        "purchase_plan.py is CATEGORY-SPECIFIC by design. Run it once per "
        "category with SCOPE set to FOODS, HOBBIES or HOUSEHOLD.")
CAT = SCOPE
CFG = SUPPLY[CAT]

# ---- DC-level demand: the sum across every store a DC serves.
# Bottom-up aggregation. Transparent and easy to audit; more complex
# reconciliation would need to earn its place with a measurable gain.
p = pd.read_parquet(PROCESSED / f"panel_{TAG}.parquet",
                    columns=KEY + ["d", "sales", "price", "in_life"])
p = p[(p["d"] >= BUY_START - BUY_WARM - 364) & (p["d"] <= TEST_END)
      & (p["in_life"] == 1)]
p["dc"] = "DC_" + p["store_key"].astype(str).str.split("::").str[0]
p["pool"] = p["item_id"].astype(str) + "|" + p["dc"]

agg = (p.groupby(["pool", "d"], observed=True)
         .agg(units=("sales", "sum"), price=("price", "mean"))
         .reset_index())

pools = np.sort(agg["pool"].unique())
days = np.arange(BUY_START - BUY_WARM - 364, TEST_END + 1)
pool_ix = {q: i for i, q in enumerate(pools)}
day_ix = {d: i for i, d in enumerate(days)}
n, T = len(pools), len(days)

D = np.zeros((n, T))
PR = np.zeros((n, T))
D[agg["pool"].map(pool_ix), agg["d"].map(day_ix)] = agg["units"]
PR[agg["pool"].map(pool_ix), agg["d"].map(day_ix)] = agg["price"]
PR = np.where(PR > 0, PR, np.nan)
PR = pd.DataFrame(PR).ffill(axis=1).bfill(axis=1).to_numpy()

SCORE_FROM = day_ix[BUY_START]
WARM_FROM = day_ix[BUY_START - BUY_WARM]
REVIEWS = [i for i in range(WARM_FROM, T) if (i - WARM_FROM) % BUY_REVIEW == 0]
print(f"pools: {n:,}   days: {T}   "
      f"reviews: {len(REVIEWS)} ({len([r for r in REVIEWS if r >= SCORE_FROM])} scored)")

cs = pd.read_csv(REPORTS / "cost_sensitivity.csv")
cs = cs[~cs["degenerate"]]
econ = cs.groupby("category")[["Cu", "Co"]].median()
CU, CO = float(econ.loc[CAT, "Cu"]), float(econ.loc[CAT, "Co"])
CAP_RATE = 0.10
print(f"{CAT}: Cu {CU:.3f}  Co {CO:.3f}   policy {CFG['policy']}")


# ==========================================================================
def replay_dc(order_rule, lead, label):
    # The DC does not start from nothing. Seed it with lead+review cover
    # from the period before the warm-up, so the first cycle is an ordinary
    # one rather than a guaranteed stockout while the first order sails.
    seed_rate = D[:, max(0, WARM_FROM - 91):WARM_FROM].mean(axis=1)
    on_hand = seed_rate * (lead + BUY_REVIEW)
    arrivals = np.zeros((n, T + max(CFG["lead"]) + 10))
    led = []

    for t in range(T):
        got = arrivals[:, t]
        on_hand = on_hand + got
        sold = np.minimum(on_hand, D[:, t])
        lost = D[:, t] - sold
        on_hand = on_hand - sold

        ordered = np.zeros(n)
        if t in REVIEWS:
            # PIPELINE: everything ordered and not yet arrived. Without this
            # the policy re-orders stock already sailing.
            pipeline = arrivals[:, t + 1:].sum(axis=1)
            ordered = np.maximum(order_rule(on_hand, pipeline, t, lead), 0)
            arrivals[:, t + lead] += ordered

        led.append(dict(t=t, sold=sold, lost=lost, ordered=ordered,
                        closing=on_hand.copy()))
        assert (on_hand >= -1e-9).all(), f"negative DC stock at t={t}"
    return led


def rate_before(t, window=91):
    """Trailing average daily demand. NOT the ML forecast — that model was
    trained on part of this window and would be predicting days it had
    memorised."""
    lo = max(0, t - window)
    return D[:, lo:t].mean(axis=1) if t > lo else np.zeros(n)


# ---- ordering rules -------------------------------------------------------
def make_sS(z, multiple):
    """(s,S): reorder point from lead-time demand plus safety stock; order
    up to S. S covers LEAD + REVIEW, because that is how long the inventory
    POSITION is exposed."""
    def rule(on_hand, pipeline, t, lead):
        rate = rate_before(t)
        sd = D[:, max(0, t - 91):t].std(axis=1) if t > 0 else np.zeros(n)

        s = rate * lead + z * sd * np.sqrt(lead)          # reorder point
        S = rate * (lead + BUY_REVIEW) + z * sd * np.sqrt(lead + BUY_REVIEW)

        position = on_hand + pipeline                      # pipeline netted
        qty = np.where(position <= s, S - position, 0.0)
        return np.ceil(qty / multiple) * multiple
    return rule


def make_seasonal(z, multiple):
    """Seasonal newsvendor for long-lead lines.

    HORIZON = the gap BETWEEN order windows, i.e. one review interval.
    NOT lead + review. The previous order covers the stretch while this one
    is sailing. Setting it to lead + review bought double last time."""
    from scipy.stats import norm
    q = CU / (CU + CO)
    zq = norm.ppf(q)

    def rule(on_hand, pipeline, t, lead):
        rate = rate_before(t)
        sd = D[:, max(0, t - 91):t].std(axis=1) if t > 0 else np.zeros(n)

        # The order covers ONE REVIEW INTERVAL, starting when it lands.
        # Lead time SHIFTS that window; it does not lengthen it.
        horizon = BUY_REVIEW
        need = rate * horizon + (zq + z) * sd * np.sqrt(horizon)

        # on_hand and pipeline are committed to the `lead` days BEFORE this
        # order lands. Only what SURVIVES that stretch is available for the
        # window being bought. Subtracting the raw position double-counts
        # it and under-buys by roughly lead/review.
        expected_use = rate * lead
        survives = np.maximum(on_hand + pipeline - expected_use, 0)

        qty = np.maximum(need - survives, 0)
        return np.ceil(qty / multiple) * multiple
    return rule


def make_cover(weeks, multiple):
    """The rule of thumb: hold N weeks of recent average demand.
    Given its best N, not a strawman one."""
    def rule(on_hand, pipeline, t, lead):
        need = rate_before(t) * 7 * weeks
        qty = np.maximum(need - (on_hand + pipeline), 0)
        return np.ceil(qty / multiple) * multiple
    return rule


def make_oracle(lead, multiple):
    """Perfect foresight: order exactly what will sell between this
    delivery and the next. THIS ARM CANNOT LOSE. If it does, the replay is
    broken, not the policy.

    Careful: on_hand and pipeline are committed to covering days t..t+lead.
    Only what SURVIVES that stretch is available for the window this order
    is buying for. Subtracting the raw position double-counts it."""
    def rule(on_hand, pipeline, t, lead_):
        a, b = t + lead_, min(t + lead_ + BUY_REVIEW, T)
        if a >= T:
            return np.zeros(n)
        need = D[:, a:b].sum(axis=1)                  # the window to cover
        consumed = D[:, t:a].sum(axis=1)              # eaten before it lands
        survives = np.maximum(on_hand + pipeline - consumed, 0)
        return np.maximum(need - survives, 0)
    return rule


# ==========================================================================
def score(led, label, lead):
    m = led[SCORE_FROM:]
    lost = np.array([r["lost"] for r in m])
    sold = np.array([r["sold"] for r in m])
    held = np.array([r["closing"] for r in m])
    price = PR[:, SCORE_FROM:].T
    demand = lost + sold

    shortage = (CU * price * lost).sum()
    capital = (held * price * CAP_RATE / 365).sum()
    writedown = (CO * PR[:, -1] * m[-1]["closing"]).sum()

    return dict(policy=label, lead_wk=lead / 7,
                cost=shortage + capital + writedown,
                shortage=shortage, capital=capital, writedown=writedown,
                fill_rate=1 - lost.sum() / demand.sum(),
                units_bought=sum(r["ordered"].sum() for r in m),
                units_demanded=demand.sum(),
                avg_stock=held.mean())

def report(df, label, baseline_col="cost"):
    """A saving is never quoted without the fill rate beside it.

    A policy that costs less while serving less demand is a TRADE-OFF, not
    a win. The cost model prices missed demand at one margin per unit and
    does not price a client who stops calling.
    """
    assert "fill_rate" in df.columns, \
        "refusing to report cost without fill_rate — see CLAUDE.md"

    real = df[df["policy"] != "ORACLE"]
    pol = real[~real["policy"].str.startswith("cover")]
    rule = real[real["policy"].str.startswith("cover")]
    best = pol.loc[pol[baseline_col].idxmin()]
    rbest = rule.loc[rule[baseline_col].idxmin()]

    delta = 100 * (rbest["cost"] - best["cost"]) / rbest["cost"]
    fill_gap = best["fill_rate"] - rbest["fill_rate"]

    verdict = ("A WIN" if delta > 0 and fill_gap >= -0.001
               else "A TRADE-OFF — cheaper but serving less" if delta > 0
               else "a loss")
    print(f"\n  {label}: best is '{best['policy']}' at {delta:+.1f}% "
          f"vs '{rbest['policy']}'")
    print(f"    fill {best['fill_rate']:.3f} vs {rbest['fill_rate']:.3f} "
          f"({fill_gap:+.3f})  ->  {verdict}")

rows = []
for lead in CFG["lead"]:
    rows.append(score(replay_dc(make_oracle(lead, 1), lead,
                                "oracle"), "ORACLE", lead))
    for mult in ORDER_MULTIPLE:
        for z in SAFETY_Z:
            rule = (make_sS(z, mult) if CFG["policy"] == "sS"
                    else make_seasonal(z, mult))
            rows.append(score(replay_dc(rule, lead, "p"),
                              f"{CFG['policy']} z={z} mult={mult}", lead))
        for wk in (4, 8, 13):
            rows.append(score(replay_dc(make_cover(wk, mult), lead, "c"),
                              f"cover N={wk}wk mult={mult}", lead))

t = pd.DataFrame(rows)

print(f"\n=== Level 4 purchasing, {CAT}, "
      f"{len(REVIEWS)} review cycles over 52 weeks ===")
for lead in CFG["lead"]:
    sub = t[t["lead_wk"] == lead / 7].copy()
    best_rule = sub[sub["policy"].str.startswith("cover")]["cost"].min()
    sub["vs_best_rule"] = 100 * sub["cost"] / best_rule
    print(f"\n--- lead {lead // 7} weeks ---")
    print(sub.sort_values("cost")
             .head(8)[["policy", "cost", "shortage", "writedown",
                       "fill_rate", "units_bought", "vs_best_rule"]]
             .to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    report(sub, f"lead {lead // 7}wk")

# ==================================================== ORACLE CONTROL ARM
print("\n=== ORACLE CONTROL ARM ===")
ok = True
for lead in CFG["lead"]:
    sub = t[t["lead_wk"] == lead / 7]
    o = sub[sub["policy"] == "ORACLE"].iloc[0]
    passed = o["fill_rate"] > 0.995 and o["cost"] <= sub["cost"].min() + 1e-6
    print(f"  lead {lead // 7:>2}wk: fill {o['fill_rate']:.1%}, "
          f"cost rank {int((sub['cost'] < o['cost']).sum()) + 1} of {len(sub)}"
          f"   {'[PASS]' if passed else '[FAIL]'}")
    ok &= passed

if not ok:
    print("\n  THE MEASURING STICK IS BENT. A policy that cannot lose has "
          "lost.\n  Fix the replay before believing any number above.")

out = REPORTS / f"purchase_{TAG}.csv"
t.to_csv(out, index=False)
print(f"\nsaved -> {out}")
    
    # ==========================================================================
# THE PURCHASE ORDER PROPOSAL
# A recommendation nobody can read is a recommendation nobody acts on.
# Every line carries the numbers that produced it and a plain reason.
# ==========================================================================
BEST_LEAD = CFG["lead"][1]          # middle lead time, for the worked example

# Pick the winning parameters from the results table rather than hardcoding
# them — otherwise the proposal drifts out of step with the sweep whenever
# the grid changes.
_sub = t[(t["lead_wk"] == BEST_LEAD / 7) & (t["policy"] != "ORACLE")]
_sub = _sub[~_sub["policy"].str.startswith("cover")]
_win = _sub.loc[_sub["cost"].idxmin(), "policy"]
BEST_Z = float(_win.split("z=")[1].split()[0])
BEST_MULT = int(_win.split("mult=")[1])
print(f"\nproposal uses the winning arm at lead {BEST_LEAD // 7}wk: {_win}")

rule = (make_sS(BEST_Z, BEST_MULT) if CFG["policy"] == "sS"
        else make_seasonal(BEST_Z, BEST_MULT))
led = replay_dc(rule, BEST_LEAD, "proposal")

t_po = REVIEWS[-1]                  # the most recent review point
row = led[t_po]
rate = rate_before(t_po)
sd = D[:, max(0, t_po - 91):t_po].std(axis=1)
on_hand = led[t_po - 1]["closing"]
pipeline = np.array([r["ordered"] for r in led[max(0, t_po - BEST_LEAD):t_po]]).sum(axis=0) \
    if t_po > 0 else np.zeros(n)

s = rate * BEST_LEAD + BEST_Z * sd * np.sqrt(BEST_LEAD)
S = rate * (BEST_LEAD + BUY_REVIEW) + BEST_Z * sd * np.sqrt(BEST_LEAD + BUY_REVIEW)
position = on_hand + pipeline
weekly = rate * 7
with np.errstate(divide="ignore", invalid="ignore"):
    cover_wk = np.where(weekly > 1e-9, position / weekly, np.inf)
qty = row["ordered"]


def reason(i):
    """Why this line says what it says."""
    if qty[i] <= 0:
        if position[i] > s[i]:
            return (f"no order: position {position[i]:.0f} is above the "
                    f"reorder point {s[i]:.0f} ({cover_wk[i]:.1f} weeks cover)")
        return "no order: no recent demand"
    driver = ("demand grew" if rate[i] > D[i, max(0, t_po - 364):t_po - 273].mean()
              else "cover ran down")
    return (f"position {position[i]:.0f} fell below reorder point "
            f"{s[i]:.0f}; {driver}; ordering up to {S[i]:.0f}, "
            f"rounded to a multiple of {BEST_MULT}")


def urgency(i):
    if cover_wk[i] < BEST_LEAD / 7:
        return "CRITICAL — cover is shorter than the lead time"
    if cover_wk[i] < (BEST_LEAD + BUY_REVIEW) / 7:
        return "HIGH — will run out before the next order lands"
    return "NORMAL"


po = pd.DataFrame({
    "pool": pools,
    "item": [q.split("|")[0] for q in pools],
    "dc": [q.split("|")[1] for q in pools],
    "on_hand": on_hand.round(0),
    "in_transit": pipeline.round(0),
    "position": position.round(0),
    "weekly_demand": weekly.round(2),
    "cover_weeks": np.where(np.isfinite(cover_wk), cover_wk.round(1), 999),
    "reorder_point": s.round(0),
    "order_up_to": S.round(0),
    "order_qty": qty.round(0),
    "urgency": [urgency(i) for i in range(n)],
    "reason": [reason(i) for i in range(n)],
})
po["value"] = (po["order_qty"] * PR[:, t_po]).round(2)

live = po[po["order_qty"] > 0].sort_values("value", ascending=False)
print(f"\n=== PURCHASE ORDER PROPOSAL — {CAT}, "
      f"lead {BEST_LEAD // 7}wk, {CFG['policy']} z={BEST_Z} ===")
print(f"  lines proposed : {len(live):,} of {n:,} pools")
print(f"  units          : {live['order_qty'].sum():,.0f}")
print(f"  value          : ${live['value'].sum():,.0f}")
print(f"\n  by urgency:")
print(live["urgency"].value_counts().to_string())

print(f"\n  top 5 lines by value:")
for _, r in live.head(5).iterrows():
    print(f"\n    {r['item']} @ {r['dc']}   qty {r['order_qty']:.0f} "
          f"(${r['value']:,.0f})   [{r['urgency']}]")
    print(f"      on hand {r['on_hand']:.0f}, in transit {r['in_transit']:.0f}, "
          f"selling {r['weekly_demand']:.1f}/wk, {r['cover_weeks']:.1f} weeks cover")
    print(f"      {r['reason']}")

po_out = REPORTS / f"purchase_order_{TAG}.csv"
po.to_csv(po_out, index=False)
print(f"\nsaved -> {po_out}")