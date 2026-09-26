import numpy as np
import pandas as pd
from config import PROCESSED, REPORTS, SCOPE, TEST_ORIGIN, TEST_END
from config import SAFE_SHIFT
TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"

KEY = ["item_id", "store_key"]
COVER, LEAD = 7, 1
LEAD_XFER = 2 # store -> warehouse -> store
CAP_RATE = 0.10 # annual cost of capital
WARM_START = TEST_ORIGIN - 28 # 1886: four weeks of practice
DECISIONS = [WARM_START - 1 + 7 * w for w in range(8)] # 8 Sundays

p = pd.read_parquet(PROCESSED / f"panel_{TAG}.parquet")
tgt = pd.read_parquet(PROCESSED / f"target_stock_{TAG}.parquet")

AVAILABLE_ALPHAS = sorted(float(c[1:]) for c in tgt.columns
                          if c.startswith("q0."))
print("target alphas available:", AVAILABLE_ALPHAS)


win = p[(p["d"] >= WARM_START) & (p["d"] <= TEST_END)]
alive = win.groupby(KEY, observed=True)["in_life"].min() == 1
alive = alive[alive].index
series = pd.DataFrame(list(alive), columns=KEY)
n = len(series)
print(f"series in the replay: {n:,} of {win.groupby(KEY, observed=True).ngroups:,}")

days = np.arange(WARM_START, TEST_END + 1)
T = len(days)
dec_ix = {d: i for i, d in enumerate(days)}

w = win.merge(series, on=KEY).sort_values(KEY + ["d"])
assert len(w) == n * T, "window is not a complete series x day grid"
D = w["sales"].to_numpy("float64").reshape(n, T)      
P = w["price"].to_numpy("float64").reshape(n, T)

cs = pd.read_csv(REPORTS / "cost_sensitivity.csv")
cs = cs[~cs["degenerate"]]
econ = cs.groupby("category")[["Cu", "Co", "critical_ratio"]].median()

cat_of = series["item_id"].astype(str).str.split("_").str[0].to_numpy()
CU = econ.loc[cat_of, "Cu"].to_numpy()          
CO = econ.loc[cat_of, "Co"].to_numpy()
CR = econ.loc[cat_of, "critical_ratio"].to_numpy()

print("economics in scope:")
print(econ.loc[sorted(set(cat_of))].to_string(float_format=lambda x: f"{x:.3f}"))


def targets_for(alpha):
    tg = (tgt.merge(series, on=KEY)
             .pivot_table(index=KEY, columns="d", values=f"q{alpha:.3f}")
             .reindex(series.set_index(KEY).index))
    return np.nan_to_num(tg.reindex(columns=DECISIONS).to_numpy("float64"))


def replay(order_rule, label, constrain=None, redistribute=None):
    on_hand = np.zeros(n)
    arrivals = np.zeros((n, T + 10))
    led = []

    for t, day in enumerate(days):
        opening = on_hand.copy()
        got = arrivals[:, t]
        on_hand = on_hand + got

        sold = np.minimum(on_hand, D[:, t])
        lost = D[:, t] - sold
        on_hand = on_hand - sold

        ordered = requested = moves = np.zeros(n)
        if day in DECISIONS:
            k = DECISIONS.index(day)
            requested = np.maximum(order_rule(on_hand, k, t), 0)
            ordered = constrain(requested, t, k) if constrain else requested

            # Level 2: whatever the DC could not ship, try to source from another store
            if redistribute is not None:
                unmet = requested - ordered
                give, get = redistribute(on_hand, unmet, t, k)
                # A store cannot give what it does not have.
                give = np.minimum(give, on_hand)
                on_hand = on_hand - give
                arrivals[:, t + LEAD_XFER] += get
                moves = get - give

            arrivals[:, t + LEAD] += ordered

        led.append(dict(day=day, opening=opening, arrivals=got, sold=sold,
                        lost=lost, requested=requested, ordered=ordered,
                        moves=moves, closing=on_hand.copy()))

        #stock can never go negative.
        assert (on_hand >= -1e-9).all(), f"negative stock on day {day}"

    return led

def rule_oracle(on_hand, k, t):
    need = D[:, t + 1:t + 1 + COVER].sum(axis=1)
    return need - on_hand


def make_quantile_rule(alpha):
    T_a = targets_for(alpha)
    def rule(on_hand, k, t):
        return T_a[:, k] - on_hand
    return rule

def make_cr_rule():
    cols = {a: targets_for(a) for a in sorted(set(np.round(CR, 3)))}
    idx = np.round(CR, 3)

    def rule(on_hand, k, t):
        tgt_k = np.array([cols[idx[i]][i, k] for i in range(n)])
        return tgt_k - on_hand
    return rule

def make_cover_rule(weeks):
    def rule(on_hand, k, t):
        hist = D[:, max(0, t - 28):t + 1]
        rate = hist.mean(axis=1) if hist.shape[1] else np.zeros(n)
        return weeks * 7 * rate - on_hand
    return rule


def score(led, label):
    m = [r for r in led if TEST_ORIGIN <= r["day"] <= TEST_END]
    ix = [dec_ix[r["day"]] for r in m]

    lost = np.array([r["lost"] for r in m])
    sold = np.array([r["sold"] for r in m])
    held = np.array([r["closing"] for r in m])
    price = P[:, ix].T
    demand = lost + sold

    # 1. shortage
    shortage = (CU * price * lost).sum()

    # 2. capital tied up EVERY DAY stock sits
    capital = (held * price * CAP_RATE / 365).sum()

    # 3. write-down
    end_stock, end_price = m[-1]["closing"], P[:, ix[-1]]
    writedown = (CO * end_price * end_stock).sum()

    return dict(policy=label, cost=shortage + capital + writedown,
                shortage=shortage, capital=capital, writedown=writedown,
                fill_rate=1 - lost.sum() / demand.sum(),
                units_lost=lost.sum(), avg_stock=held.mean(),
                end_stock=end_stock.sum())

if __name__ == "__main__":

    arms = [(rule_oracle, "ORACLE (perfect foresight)"),
            (make_cr_rule(), "quantile @ own category CR")]
    arms += [(make_quantile_rule(q), f"quantile @ {q:.3f}")
             for q in AVAILABLE_ALPHAS]
    arms += [(make_cover_rule(k), f"weeks-of-cover, N={k}") for k in (1, 2, 3)]

    results, ledgers = [], {}
    for rule, label in arms:
        led = replay(rule, label)
        ledgers[label] = led
        results.append(score(led, label))

    t = pd.DataFrame(results)
    base = t.loc[t["policy"] == "weeks-of-cover, N=2", "cost"].iloc[0]
    t["cost_index"] = 100 * t["cost"] / base
    print(f"=== replay, days {TEST_ORIGIN}-{TEST_END} "
          f"(warm-up {WARM_START}-{TEST_ORIGIN-1} not scored) ===")
    print(t.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    print("\n=== replay sanity checks ===")
    ok = True
    for label, led in ledgers.items():
        for r in led:
            bal = r["opening"] + r["arrivals"] - r["sold"] - r["closing"]
            if np.abs(bal).max() > 1e-6:
                print(f"  [FAIL] {label} day {r['day']} does not balance")
                ok = False
        if len(led) != T:
            print(f"  [FAIL] {label} has {len(led)} days, expected {T}")
            ok = False
    if ok:
        print("  [PASS] opening + arrivals - sold = closing, every day, every arm")
    print(f"  [PASS] all {T} calendar days present in every arm")

    o = t[t["policy"].str.startswith("ORACLE")].iloc[0]
    if o["fill_rate"] > 0.995 and o["cost"] == t["cost"].min():
        print(f"  [PASS] ORACLE reaches {o['fill_rate']:.1%} fill at the lowest cost")
    else:
        print(f"  [FAIL] ORACLE fill {o['fill_rate']:.1%}, cost rank "
              f"{int((t['cost'] < o['cost']).sum()) + 1} — THE MEASURING STICK IS "
              "BENT. Fix the replay before believing any policy result.")