import gc
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.cluster import KMeans
from config import (PROCESSED, REPORTS, SCOPE, SAFE_SHIFT, TEST_ORIGIN,
                    TEST_END, H_COMPARE, TRAIN_END)
from metrics import mase_scale, evaluate
 
KEY = ["item_id", "store_key"]
TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"

SAMPLE_ROWS = 12_000_000
SEED_FLOOR = (42, 7, 2024)
 
PARAMS = dict(objective="l1", metric="l1", learning_rate=0.10,
              num_leaves=63, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              verbosity=-1, num_threads=-1)
ROUNDS, STOP = 400, 30
 
 
# load and covert 
p = pd.read_parquet(PROCESSED / f"panel_{TAG}.parquet")
 
BASE = [c for c in p.columns if c.startswith(
    ("lag_", "roll_", "days_since", "price", "is_", "has_event",
     "wday", "month"))]
BASE = [c for c in BASE if c != "in_life"]
print(f"features ({len(BASE)}): {BASE}")
 
live = (p["in_life"] == 1)
is_tr = live & (p["split"] == "train")
is_va = live & (p["split"] == "valid")
is_ev = live & (p["d"] >= TEST_ORIGIN) & (p["d"] <= TEST_END)
 
prof = (p.loc[is_tr].groupby(["store_key", "wday"], observed=True)["sales"]
          .mean().unstack().fillna(0))
prof = prof.div(prof.mean(axis=1), axis=0)          
prof["volume"] = p.loc[is_tr].groupby("store_key", observed=True)["sales"].mean()
prof.columns = prof.columns.astype(str)             
km = KMeans(n_clusters=3, n_init=20, random_state=42).fit(prof)
clusters = pd.Series(km.labels_, index=prof.index, name="store_cluster")
print("store clusters:", dict(clusters.value_counts()))
 
cluster_col = p["store_key"].map(clusters).astype("float32").to_numpy()
 
ev = p.loc[is_ev, KEY + ["d", "sales", "demand_class"]].copy()
ev["h"] = ev["d"] - TEST_ORIGIN + 1
ev_mask = (ev["h"] <= H_COMPARE).to_numpy()
scale = mase_scale(p.loc[p["d"] < TEST_ORIGIN, KEY + ["d", "sales", "in_life"]])
 
ma_src = p.loc[live & (p["d"] > TRAIN_END - 91) & (p["d"] <= TRAIN_END)]
ma = ma_src.groupby(KEY, observed=True)["sales"].mean().rename("ma")
ma_pred = ev.merge(ma, on=KEY, how="left")["ma"].fillna(0).to_numpy()
del ma_src, ma
 
FEATS = BASE + ["store_cluster"]
COLS = {c: i for i, c in enumerate(FEATS)}
 
n_rows = len(p)
X = np.empty((n_rows, len(FEATS)), dtype="float32")
for c, i in COLS.items():
    X[:, i] = (cluster_col if c == "store_cluster"
               else p[c].to_numpy("float32"))
y = p["sales"].to_numpy("float32")
 
tr_ix = np.flatnonzero(is_tr.to_numpy())
va_ix = np.flatnonzero(is_va.to_numpy())
ev_ix = np.flatnonzero(is_ev.to_numpy())
 
del p, live, is_tr, is_va, is_ev, cluster_col
gc.collect()
 
rng = np.random.default_rng(42)
if len(tr_ix) > SAMPLE_ROWS:
    tr_ix = rng.choice(tr_ix, SAMPLE_ROWS, replace=False)
    tr_ix.sort()
    print(f"training on a {SAMPLE_ROWS:,}-row subsample "
          f"(same rows for every arm)")
 
print(f"train {len(tr_ix):,}   valid {len(va_ix):,}   eval {len(ev_ix):,}")
print(f"matrix: {X.nbytes / 1e9:.2f} GB\n")
 
def run(feats, seed=42, tag=""):
    ci = [COLS[c] for c in feats]
 
    dtr = lgb.Dataset(X[np.ix_(tr_ix, ci)], y[tr_ix],
                      feature_name=list(feats), free_raw_data=True)
    dva = lgb.Dataset(X[np.ix_(va_ix, ci)], y[va_ix],
                      feature_name=list(feats), reference=dtr,
                      free_raw_data=True)
 
    m = lgb.train({**PARAMS, "seed": seed, "bagging_seed": seed,
                   "feature_fraction_seed": seed},
                  dtr, num_boost_round=ROUNDS, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(STOP, verbose=False)])
 
    pred = np.clip(m.predict(X[np.ix_(ev_ix, ci)]), 0, None)
    del dtr, dva, m
    gc.collect()
 
    sub = ev[ev_mask]
    r = evaluate(sub, pd.Series(pred[ev_mask], index=sub.index), scale, tag)
    return r["MASE"], pred
 
 
# noise floor
print("=== noise floor: identical model, 3 seeds ===")
floor = []
for s in SEED_FLOOR:
    m, base_pred = run(BASE, seed=s, tag=f"seed_{s}")
    floor.append(m)
    print(f"  seed {s:5}: MASE {m:.4f}")
 
base_mase = float(np.mean(floor))
noise = (max(floor) - min(floor)) / base_mase
print(f"\n  mean {base_mase:.4f}   spread {noise:.2%}  <-- THE BAR TO CLEAR")
 
 
def verdict(mase, label):
    delta = (base_mase - mase) / base_mase
    real = abs(delta) > noise
    print(f"  {label:30} MASE {mase:.4f}   {delta:+.2%}   "
          f"{'REAL' if real else 'under the noise floor'}")
    return dict(test=label, mase=mase, delta=delta, real=real)
 
 
rows = []
print("\n=== ablations ===")
 
# Targeted calendar: does SNAP earn its place?
rows.append(verdict(run([f for f in BASE if f not in ("is_snap", "has_event")],
                        tag="no_snap")[0], "drop SNAP + events"))
 
# Generic seasonality. 
rows.append(verdict(run([f for f in BASE if f not in
                         ("month", "wday", "is_weekend")],
                        tag="no_seasonality")[0], "drop generic seasonality"))
 
# Price
rows.append(verdict(run([f for f in BASE if not f.startswith("price")],
                        tag="no_price")[0], "drop all price features"))
 
# The year-ago lag, which is the most expensive feature in coverage terms
if "lag_364" in BASE:
    rows.append(verdict(run([f for f in BASE if f != "lag_364"],
                            tag="no_lag364")[0], "drop last-year lag"))
 
 
# store clustering
print("\n=== k-means store clustering ===")
rows.append(verdict(run(BASE + ["store_cluster"], tag="clustered")[0],
                    "add store cluster"))
 
 
# forecast combination
print("\n=== forecast combination ===")
print("  blend = w * lightgbm + (1-w) * ma_91")
sub = ev[ev_mask]
best_w, best_m = None, 1e9
for w in np.arange(0.0, 1.01, 0.1):
    blend = w * base_pred + (1 - w) * ma_pred
    m = evaluate(sub, pd.Series(blend[ev_mask], index=sub.index),
                 scale, "b")["MASE"]
    print(f"    w={w:.1f}  {m:.4f}")
    if m < best_m:
        best_m, best_w = m, w
 
print(f"\n  best on TEST: w={best_w:.1f}, MASE {best_m:.4f}  "
      f"({(base_mase - best_m) / base_mase:+.2%} vs pure LightGBM)")
print("  NOTE: that weight was chosen ON THE TEST SET and is not a result.")
print("  Only a weight tuned on validation would be reportable. The gap")
print("  between the two is itself the finding.")
 
rows.append(dict(test=f"combination @ w={best_w:.1f} (test-tuned)",
                 mase=best_m, delta=(base_mase - best_m) / base_mase,
                 real=abs((base_mase - best_m) / base_mase) > noise))
 
t = pd.DataFrame(rows)
t["noise_floor"] = noise
t["base_mase"] = base_mase
out = REPORTS / f"ablations_{TAG}.csv"
t.to_csv(out, index=False)
 
print(f"""
--- HOW TO READ THIS ---
The noise floor is {noise:.2%}: the spread across three seeds of a model
that did not change. Any effect smaller than that is not an effect.
 
Training used a {len(tr_ix):,}-row subsample, identical across every arm.
This file measures DIFFERENCES between arms, not absolute accuracy — the
headline MASE comes from forecast.py on full data.
 
saved -> {out}
""")