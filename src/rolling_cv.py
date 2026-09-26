"""Rolling-origin cross-validation.
 
Everything else rests on ONE 28-day window. This runs five, each with its
own model trained only on data up to its own origin. If the saving holds
across all five, it is a result. If it swings wildly, it was a lucky month.
 
PERFORMANCE NOTE. The first version of this file took roughly 48 minutes
per model on the full panel — twelve hours for fifteen models — and almost
none of that was spent training. It was spent copying: `p[mask]` on a
59m-row frame, `t[FEATS]` inside every prediction, a pandas merge per
origin.
 
This version exploits a fact the verification suite already proves:
**the panel is a perfect grid.** Rows == series x days, sorted by
(item, store, day), with no gaps. So every per-series quantity reshapes to
(30,490 x 1,941) and window selection becomes column slicing on a numpy
array rather than a boolean mask over 59 million rows.
 
The arithmetic is identical. Only the copying is gone.
"""
 
import gc
import numpy as np
import pandas as pd
import lightgbm as lgb
from config import (PROCESSED, REPORTS, SCOPE, SAFE_SHIFT, N_DAYS)
 
KEY = ["item_id", "store_key"]
TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"
COVER, LEAD, WARM = 7, 1, 28
CAP_RATE = 0.10
 
ORIGINS = [1661, 1717, 1773, 1829, 1885]
 
# Centred on the optimum the single-window replay actually found (0.75),
# rather than spanning a range chosen before that was known.
ALPHAS = [0.686, 0.75, 0.85]
COVER_N = [1, 2, 3]
 
# CV measures the SPREAD ACROSS ORIGINS, not a new headline figure. A
# subsample and a reduced boosting budget are applied identically at every
# origin and every alpha, so no arm is advantaged. The headline comes from
# full-data models in order_plan.py.
SAMPLE_ROWS = 8_000_000
ROUNDS, STOP = 400, 30
 
MODELS = PROCESSED / "models"
MODELS.mkdir(parents=True, exist_ok=True)
 
# ==========================================================================
# LOAD, RESHAPE, FREE
# ==========================================================================
p = pd.read_parquet(PROCESSED / f"panel_{TAG}.parquet")
p = p.sort_values(KEY + ["d"], ignore_index=True)
 
FEATS = [c for c in p.columns if c.startswith(
    ("lag_", "roll_", "days_since", "price", "is_", "has_event",
     "wday", "month"))]
FEATS = [c for c in FEATS if c != "in_life"]
 
n_rows = len(p)
n_ser = n_rows // N_DAYS
assert n_ser * N_DAYS == n_rows, \
    "panel is not a complete series x day grid — see verify.py check 2"
print(f"grid: {n_ser:,} series x {N_DAYS} days   features {len(FEATS)}")
 
# ---- per-series matrices, one reshape each
Dm = p["sales"].to_numpy("float32").reshape(n_ser, N_DAYS)
Pm = p["price"].to_numpy("float32").reshape(n_ser, N_DAYS)
Lm = p["in_life"].to_numpy("int8").reshape(n_ser, N_DAYS)
 
# ---- 7-day forward target, computed on the MATRIX. No groupby, no shift.
Y7 = np.zeros_like(Dm)
LF = np.zeros_like(Lm, dtype="int8")
for k in range(1, COVER + 1):
    Y7[:, :N_DAYS - k] += Dm[:, k:]
    LF[:, :N_DAYS - k] += Lm[:, k:]
USABLE = (LF == COVER) & (Lm == 1)
USABLE[:, N_DAYS - COVER:] = False          # window runs off the end
del LF
 
# ---- the feature matrix, float32, one copy
X = np.empty((n_rows, len(FEATS)), dtype="float32")
for i, c in enumerate(FEATS):
    X[:, i] = p[c].to_numpy("float32")
 
# ---- category per series, from the categorical codes
_cats = p["item_id"].cat.categories
_short = pd.Categorical([c.split("_")[0] for c in _cats])
cat_of = np.asarray(_short.categories)[
    _short.codes[p["item_id"].cat.codes.to_numpy()[::N_DAYS]]]
 
cs = pd.read_csv(REPORTS / "cost_sensitivity.csv")
cs = cs[~cs["degenerate"]]
econ = cs.groupby("category")[["Cu", "Co"]].median()
CU_S = econ.loc[cat_of, "Cu"].to_numpy()
CO_S = econ.loc[cat_of, "Co"].to_numpy()
 
del p
gc.collect()
print(f"matrices built: {X.nbytes / 1e9:.2f} GB feature block\n")
 
y7_flat = Y7.reshape(-1)
usable_flat = USABLE.reshape(-1)
day_flat = np.tile(np.arange(1, N_DAYS + 1), n_ser)
rng = np.random.default_rng(42)
 
 
# ==========================================================================
def train(alpha, origin):
    """One model per (alpha, origin). The origin is in the filename, so a
    model can never be reused across origins by accident."""
    path = MODELS / f"cv_{TAG}_q{alpha:.3f}_o{origin}.txt"
    if path.exists():
        return lgb.Booster(model_file=str(path))
 
    tr_ix = np.flatnonzero(usable_flat & (day_flat <= origin - 28 - COVER))
    va_ix = np.flatnonzero(usable_flat & (day_flat > origin - 28)
                           & (day_flat <= origin - COVER))
    if len(tr_ix) > SAMPLE_ROWS:
        tr_ix = rng.choice(tr_ix, SAMPLE_ROWS, replace=False)
        tr_ix.sort()
 
    dtr = lgb.Dataset(X[tr_ix], y7_flat[tr_ix], free_raw_data=True)
    dva = lgb.Dataset(X[va_ix], y7_flat[va_ix], reference=dtr,
                      free_raw_data=True)
    m = lgb.train(
        dict(objective="quantile", alpha=alpha, metric="quantile",
             learning_rate=0.10, num_leaves=63, min_data_in_leaf=200,
             feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
             verbosity=-1, num_threads=-1, seed=42),
        dtr, num_boost_round=ROUNDS, valid_sets=[dva],
        callbacks=[lgb.early_stopping(STOP, verbose=False)])
    m.save_model(str(path))
    del dtr, dva
    gc.collect()
    return m
 
 
def run_origin(origin):
    warm_start = origin + 1
    score_start = origin + 1 + WARM
    score_end = score_start + 27
 
    c0, c1 = warm_start - 1, score_end          # column slice, 0-based
    alive = Lm[:, c0:c1].min(axis=1) == 1
    ser = np.flatnonzero(alive)
    n = len(ser)
 
    D = Dm[np.ix_(ser, range(c0, c1))].astype("float64")
    P = Pm[np.ix_(ser, range(c0, c1))].astype("float64")
    CU, CO = CU_S[ser], CO_S[ser]
    T = c1 - c0
 
    decisions = list(range(0, T, 7))
    score_ix = [i for i in range(T) if warm_start + i >= score_start]
 
    # ---- decision-day rows, by grid arithmetic rather than a merge
    targets = {}
    for a in ALPHAS:
        m = train(a, origin)
        tg = np.zeros((n, len(decisions)))
        for j, t in enumerate(decisions):
            d = warm_start + t                       # 1-based day
            rows = ser * N_DAYS + (d - 1)
            tg[:, j] = np.clip(m.predict(X[rows]), 0, None)
        targets[a] = tg
        del m
        gc.collect()
        print(f"    alpha {a:.3f} ready")
 
    # ---- replay: one function, every arm
    def cost_of(rule):
        on_hand = np.zeros(n)
        arr = np.zeros((n, T + 10))
        lost_t, held_t = [], []
        for t in range(T):
            on_hand = on_hand + arr[:, t]
            sold = np.minimum(on_hand, D[:, t])
            lost = D[:, t] - sold
            on_hand = on_hand - sold
            if t in decisions:
                arr[:, t + LEAD] += np.maximum(
                    rule(on_hand, decisions.index(t), t), 0)
            lost_t.append(lost)
            held_t.append(on_hand.copy())
            assert (on_hand >= -1e-9).all()
        L = np.array(lost_t)[score_ix]
        H = np.array(held_t)[score_ix]
        pr = P[:, score_ix].T
        cost = ((CU * pr * L).sum() + (H * pr * CAP_RATE / 365).sum()
                + (CO * P[:, score_ix[-1]] * H[-1]).sum())
        fill = 1 - L.sum() / D[:, score_ix].sum()
        return cost, fill
 
    out = []
    for a in ALPHAS:
        Ta = targets[a]
        c, f = cost_of(lambda oh, k, t, Ta=Ta: Ta[:, k] - oh)
        out.append(dict(origin=origin, arm=f"quantile @ {a:.3f}",
                        family="quantile", cost=c, fill=f))
    for k in COVER_N:
        def rule(oh, kk, t, k=k):
            hist = D[:, max(0, t - 28):t + 1]
            return k * 7 * hist.mean(axis=1) - oh
        c, f = cost_of(rule)
        out.append(dict(origin=origin, arm=f"cover N={k}",
                        family="cover", cost=c, fill=f))
    return out
 
 
rows = []
for o in ORIGINS:
    print(f"\n--- origin {o}: score days {o+29}-{o+56} ---")
    rows += run_origin(o)
 
t = pd.DataFrame(rows)
 
# ---- per origin: best quantile arm that MATCHES the baseline fill
print("\n=== per-origin comparison ===")
res = []
for o in ORIGINS:
    sub = t[t["origin"] == o]
    cov = sub[sub["family"] == "cover"]
    base = cov.loc[cov["cost"].idxmin()]
    ok = sub[(sub["family"] == "quantile") & (sub["fill"] >= base["fill"])]
    if len(ok) == 0:
        q = sub[sub["family"] == "quantile"]
        bf = q.loc[q["fill"].idxmax()]
        print(f"  origin {o}: NO quantile arm matches baseline fill "
              f"{base['fill']:.4f} — best is {bf['fill']:.4f} "
              f"({bf['arm']}), short by {base['fill'] - bf['fill']:.4f}")
        continue
    best = ok.loc[ok["cost"].idxmin()]
    res.append(dict(origin=o, best=best["arm"], baseline=base["arm"],
                    saving=100 * (1 - best["cost"] / base["cost"]),
                    fill=best["fill"], base_fill=base["fill"]))
 
r = pd.DataFrame(res)
print(r.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
 
if len(r):
    m, sd = r["saving"].mean(), r["saving"].std(ddof=1)
    print(f"""
=== THE ANSWER ===
  mean saving across {len(r)} origins : {m:+.2f}%
  standard deviation                 : {sd:.2f}
  range                              : {r['saving'].min():+.2f}% to {r['saving'].max():+.2f}%
  origins where the policy wins      : {(r['saving'] > 0).sum()} of {len(r)}
 
  A single-window result means little if the spread across origins is wide.
  Report the MEAN and the RANGE, not one window.
 
  Models trained on a {SAMPLE_ROWS:,}-row subsample with a {ROUNDS}-round
  budget, applied identically at every origin. This file measures the
  spread; the headline saving comes from full-data models.
""")
 
out = REPORTS / f"rolling_cv_{TAG}.csv"
t.to_csv(out, index=False)
print(f"saved -> {out}")