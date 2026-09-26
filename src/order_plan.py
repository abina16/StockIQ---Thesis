import gc
import numpy as np
import pandas as pd
import lightgbm as lgb
from config import (PROCESSED, REPORTS, SCOPE, TRAIN_END, VALID_END,
                    TEST_ORIGIN, TEST_END)
from config import in_scope, ALPHA_GRID
from config import SAFE_SHIFT
 
TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"
KEY = ["item_id", "store_key"]
COVER = 7  # days one order must last
CHUNK = 4_000_000 # rows per prediction batch
 
p = pd.read_parquet(PROCESSED / f"panel_{TAG}.parquet")
p = p.sort_values(KEY + ["d"], ignore_index=True)
 
cs = pd.read_csv(REPORTS / "cost_sensitivity.csv")
cs = cs[~cs["degenerate"]]
econ = cs.groupby("category")[["Cu", "Co", "critical_ratio"]].median()
print("critical ratios (median scenario):")
print(econ.to_string(float_format=lambda x: f"{x:.3f}"))
 
CATS = in_scope()
CRS = {c: float(econ.loc[c, "critical_ratio"]) for c in CATS}
print("\ncritical ratio per category in scope:",
      {c: round(v, 3) for c, v in CRS.items()})
 
CR = float(np.median(list(CRS.values())))
print(f"reference alpha for comparisons: {CR:.3f}")
 
_cats = p["item_id"].cat.categories
_short = pd.Categorical([c.split("_")[0] for c in _cats])
p["cat"] = pd.Categorical.from_codes(
    _short.codes[p["item_id"].cat.codes.to_numpy()],
    categories=_short.categories)
print(f"categories in panel: {list(_short.categories)}")
 
ALPHAS = sorted(set([round(v, 3) for v in CRS.values()] + ALPHA_GRID))
print("training targets at alphas:", ALPHAS)

n = len(p)
gs = p.groupby(KEY, observed=True)["sales"]
gl = p.groupby(KEY, observed=True)["in_life"]
 
y7 = np.zeros(n, dtype="float32")
have_all = np.ones(n, dtype=bool) 
live_fwd = np.zeros(n, dtype="int8")
 
for k in range(1, COVER + 1):
    s = gs.shift(-k)
    have_all &= s.notna().to_numpy()
    y7 += s.fillna(0).to_numpy("float32")
    del s
 
    l = gl.shift(-k)
    live_fwd += l.fillna(0).to_numpy("int8")
    del l
 
p["y7"] = y7
p["usable"] = have_all & (live_fwd == COVER) & (p["in_life"] == 1).to_numpy()
del y7, have_all, live_fwd, gs, gl
gc.collect()
 
FEATS = [c for c in p.columns if c.startswith(
    ("lag_", "roll_", "days_since", "price", "is_", "has_event",
     "wday", "month"))]
FEATS = [c for c in FEATS if c not in ("in_life", "is_snap_x", "price_y")]
print(f"features ({len(FEATS)}): {FEATS}")
 
NEED = FEATS + ["y7"]
m_tr = (p["usable"] & (p["d"] <= TRAIN_END - COVER)).to_numpy()
m_va = (p["usable"] & (p["d"] > TRAIN_END) & (p["d"] <= VALID_END - COVER)).to_numpy()
 
tr = p.loc[m_tr, NEED]
va = p.loc[m_va, NEED]
 
origins = [TEST_ORIGIN - 1 + 7 * w for w in range(4)]
m_ev = (p["usable"] & p["d"].isin(origins)).to_numpy()
ev = p.loc[m_ev, KEY + ["d", "cat", "y7"] + FEATS].copy()
 
CU_EV = ev["cat"].map(econ["Cu"]).to_numpy("float64")
CO_EV = ev["cat"].map(econ["Co"]).to_numpy("float64")
 
print(f"\ntrain {len(tr):,}   valid {len(va):,}   "
      f"decisions {len(ev):,} ({len(origins)} weekly origins x "
      f"{ev.groupby(KEY, observed=True).ngroups:,} series)")
 
 
def quantile_model(q, target, frame_tr, frame_va):
    dtr = lgb.Dataset(frame_tr[FEATS], frame_tr[target], free_raw_data=True)
    dva = lgb.Dataset(frame_va[FEATS], frame_va[target],
                      reference=dtr, free_raw_data=True)
    m = lgb.train(
        dict(objective="quantile", alpha=q, metric="quantile",
             learning_rate=0.10, num_leaves=63, min_data_in_leaf=100,
             feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
             verbosity=-1, num_threads=-1, seed=42),
        dtr, num_boost_round=600, valid_sets=[dva],
        callbacks=[lgb.early_stopping(50, verbose=False)])
    del dtr, dva
    gc.collect()
    return m
 
 
def predict_chunked(model, frame, out=None):
    m = len(frame)
    if out is None:
        out = np.empty(m, dtype="float32")
    for a in range(0, m, CHUNK):
        b = min(a + CHUNK, m)
        out[a:b] = np.clip(model.predict(frame.iloc[a:b][FEATS]), 0, None)
    return out
 
 
def newsvendor_cost(order, demand, price):
    short = np.maximum(demand - order, 0)
    over = np.maximum(order - demand, 0)
    return (CU_EV * price * short + CO_EV * price * over).sum()
 
 
def score(order, label):
    d, pr = ev["y7"].to_numpy(), ev["price"].to_numpy()
    order = np.maximum(order, 0)
    return dict(
        policy=label,
        cost=newsvendor_cost(order, d, pr),
        fill_rate=1 - np.maximum(d - order, 0).sum() / d.sum(),
        units_ordered=order.sum(),
        units_demanded=d.sum(),
        stockout_weeks=float((d > order).mean()),
    )
 
print(f"\n=== training aggregate quantile model at CR {CR:.3f} ===")
m_agg = quantile_model(CR, "y7", tr, va)
pred_agg = predict_chunked(m_agg, ev)
 
print("=== training DAILY quantile model, for the summation comparison ===")
m_day_tr = (p["split"] == "train") & (p["in_life"] == 1)
m_day_va = (p["split"] == "valid") & (p["in_life"] == 1)
tr_d = p.loc[m_day_tr.to_numpy(), FEATS + ["sales"]]
va_d = p.loc[m_day_va.to_numpy(), FEATS + ["sales"]]
m_day = quantile_model(CR, "sales", tr_d, va_d)
del tr_d, va_d
gc.collect()
 
p["_dq"] = predict_chunked(m_day, p)
 
summed = np.zeros(n, dtype="float32")
gd = p.groupby(KEY, observed=True)["_dq"]
for k in range(1, COVER + 1):
    summed += gd.shift(-k).fillna(0).to_numpy("float32")
pred_sum = summed[m_ev]
del summed, gd
p.drop(columns="_dq", inplace=True)
gc.collect()
 
m_med = quantile_model(0.50, "y7", tr, va)
pred_med = predict_chunked(m_med, ev)
 
rows = [score(pred_med, "median (what L1 orders)"),
        score(pred_agg, f"aggregate quantile @ {CR:.2f}"),
        score(pred_sum, f"summed daily quantiles @ {CR:.2f}")]
 
print("\n=== policy comparison, 4 weekly decisions ===")
t = pd.DataFrame(rows)
t["cost_index"] = 100 * t["cost"] / t.loc[0, "cost"]
print(t.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
 
over = (pred_sum.sum() / pred_agg.sum() - 1)
print(f"\nsummed daily quantiles order {over:+.1%} vs the aggregate model.")
print("Summing upper quantiles assumes every day goes badly at once;")
print("the quantile of a weekly total is lower than seven daily quantiles.")
 
del m_day, m_med, pred_med, pred_sum
gc.collect()
 
 
print("\n=== service-level sweep: is the optimum interior? ===")
decision_days = [TEST_ORIGIN - 1 - 7 * w for w in range(4, 0, -1)] + origins
m_dec = (p["usable"] & p["d"].isin(decision_days)).to_numpy()
dec = p.loc[m_dec, KEY + ["d", "y7"] + FEATS].copy()
out = dec[KEY + ["d", "price", "y7"]].copy()
 
sweep = []
for q in ALPHAS:
    mq = m_agg if abs(q - CR) < 1e-6 else quantile_model(q, "y7", tr, va)
    s = score(predict_chunked(mq, ev), f"q={q:.2f}")
    s["alpha"] = q
    sweep.append(s)
    out[f"q{q:.3f}"] = predict_chunked(mq, dec)
    if mq is not m_agg:
        del mq
        gc.collect()
    print(f"  alpha {q:.3f} done")
 
sw = pd.DataFrame(sweep)
sw["cost_index"] = 100 * sw["cost"] / sw["cost"].min()
print(sw[["alpha", "cost", "cost_index", "fill_rate", "stockout_weeks"]]
      .to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
 
best = sw.loc[sw["cost"].idxmin(), "alpha"]
if best in (sw["alpha"].min(), sw["alpha"].max()):
    print(f"\n  WARNING: best alpha {best} is at the edge of the sweep.")
else:
    print(f"\n  best alpha {best:.2f} is INTERIOR. "
          f"Theory predicted the critical ratio {CR:.3f}.")
 
sw.to_csv(REPORTS / f"service_level_sweep_{TAG}.csv", index=False)
out.to_parquet(PROCESSED / f"target_stock_{TAG}.parquet", index=False)
print(f"saved {len(out):,} rows at {len(decision_days)} decision days")