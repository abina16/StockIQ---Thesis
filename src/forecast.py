import numpy as np
import pandas as pd
from config import N_DAYS, TRAIN_END, VALID_END
from config import (PROCESSED, REPORTS, SCOPE, TEST_ORIGIN, TEST_END,
                    H_DECISION, H_COMPARE, SAFE_SHIFT)
import lightgbm as lgb

TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"
from metrics import mase_scale, evaluate, report

KEY = ["item_id", "store_key"]

p = pd.read_parquet(PROCESSED / f"panel_{TAG}.parquet")

# Everything a model may see
hist = p[(p["d"] < TEST_ORIGIN) & (p["in_life"] == 1)]
ev = p[(p["d"] >= TEST_ORIGIN) & (p["d"] <= TEST_END) & (p["in_life"] == 1)].copy()

print(f"history : days 1..{TEST_ORIGIN - 1}   ({len(hist):,} in-life rows)")
print(f"eval    : days {TEST_ORIGIN}..{TEST_END}  ({len(ev):,} rows, "
      f"{ev.groupby(KEY, observed=True).ngroups:,} series)")

# Horizon position
ev["h"] = ev["d"] - TEST_ORIGIN + 1
ev["week"] = ((ev["h"] - 1) // 7) + 1

SCALE_COLS = KEY + ["d", "sales", "in_life"]
scale = mase_scale(p.loc[p["d"] < TEST_ORIGIN, SCALE_COLS])

def per_series(fn, label):
    v = fn().rename(label).reset_index()
    return ev.merge(v, on=KEY, how="left")[label].fillna(0).to_numpy()

last_day = hist["d"].max()
g = hist.groupby(KEY, observed=True)["sales"]

preds = {}

# Always zero on 60%-zero data.
preds["always_zero"] = np.zeros(len(ev))

# Naive: repeat the last observed day
preds["naive"] = per_series(lambda: g.last(), "naive")

# Seasonal naive: same weekday last week. Lag 7, not 1.
sn = hist[hist["d"] > last_day - 7].sort_values("d")
sn = sn.set_index(KEY + ["d"])["sales"]
ev["_sn_src"] = last_day - 6 + ((ev["h"] - 1) % 7)
preds["seasonal_naive"] = (
    ev.set_index(KEY + ["_sn_src"]).index.map(sn).to_numpy()
)
preds["seasonal_naive"] = np.nan_to_num(preds["seasonal_naive"].astype(float))

# Moving averages over the trailing window.
for w in (7, 28, 91):
    win = hist[hist["d"] > last_day - w]
    preds[f"ma_{w}"] = per_series(
        lambda w=win: w.groupby(KEY, observed=True)["sales"].mean(), f"ma_{w}"
    )
# Evaluate
def score(mask, label):
    sub = ev[mask]
    res = [evaluate(sub, pd.Series(v[mask.to_numpy()], index=sub.index),
                    scale, name, by="demand_class")
           for name, v in preds.items()]
    print(f"\n=== {label} ===")
    print(report(res))
    return res


daily_7 = score(ev["h"] <= H_DECISION, f"daily, days 1-{H_DECISION} (decision week)")
daily_28 = score(ev["h"] <= H_COMPARE, f"daily, days 1-{H_COMPARE} (M5 comparable)")

# weekly totals
print("\n=== weekly totals (Mon-Sun) ===")
wk_actual = ev.groupby(KEY + ["week"], observed=True)["sales"].sum()
rows = []
for name, v in preds.items():
    ev["_p"] = v
    wk_pred = ev.groupby(KEY + ["week"], observed=True)["_p"].sum()
    err = (wk_actual - wk_pred).abs()
    rows.append({
        "model": name,
        "MAE_week": err.mean(),
        "bias_week": (wk_pred - wk_actual).mean(),
        "MAE_week1": err.xs(1, level="week").mean(),
    })
print(pd.DataFrame(rows).sort_values("MAE_week")
      .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n=== MASE by week, best MA ===")
ev["_p"] = preds["ma_28"]
for w in sorted(ev["week"].unique()):
    sub = ev[ev["week"] == w]
    r = evaluate(sub, sub["_p"], scale, f"week_{w}")
    print(f"  week {w}: MASE {r['MASE']:.4f}   bias {r['bias']:+.4f}")

#Croston/TSB/SBA
srt = p.sort_values(KEY + ["d"])
series_ix = srt[KEY].drop_duplicates().reset_index(drop=True)
n_series = len(series_ix)
assert len(srt) == n_series * N_DAYS

Y = srt["sales"].to_numpy(dtype="float32").reshape(n_series, N_DAYS)
L = srt["in_life"].to_numpy(dtype=bool).reshape(n_series, N_DAYS)
print(f"\nmatrix: {Y.shape}")

del srt        
import gc; gc.collect()

def croston_family(upto_day, alpha=0.1, beta=0.1):
    n = Y.shape[0]
    z = np.zeros(n, dtype="float32")      
    per = np.ones(n, dtype="float32")     
    q = np.zeros(n, dtype="float32")      
    seeded = np.zeros(n, dtype=bool)

    z_t = np.zeros(n, dtype="float32")    
    prob = np.zeros(n, dtype="float32")   

    for t in range(upto_day):             
        live = L[:, t]
        y = Y[:, t]
        occ = live & (y > 0)

        q[live] += 1
        
        first = occ & ~seeded
        z[first] = y[first]               
        per[first] = q[first]             
        seeded |= first

        upd = occ & seeded & ~first
        z[upd] = alpha * y[upd] + (1 - alpha) * z[upd]
        per[upd] = alpha * q[upd] + (1 - alpha) * per[upd]
        q[occ] = 0

        prob[live] = beta * occ[live] + (1 - beta) * prob[live]
        z_t[occ] = alpha * y[occ] + (1 - alpha) * z_t[occ]
        z_t[occ & (z_t == 0)] = y[occ & (z_t == 0)]

    croston = np.where(per > 0, z / np.maximum(per, 1e-6), 0.0)
    return {
        "croston": croston,
        "sba": croston * (1 - alpha / 2),
        "tsb": prob * z_t,
    }


def broadcast(vec, target):
    f = series_ix.copy()
    f["_f"] = vec
    return target.merge(f, on=KEY, how="left")["_f"].fillna(0).to_numpy()

valid = p[(p["d"] > TRAIN_END) & (p["d"] <= VALID_END) & (p["in_life"] == 1)]
v_scale = mase_scale(p.loc[p["d"] <= TRAIN_END, SCALE_COLS])

print("\n=== tuning alpha/beta on VALIDATION (days 1886-1913) ===")
best = {}
for a in (0.05, 0.10, 0.20, 0.30):
    for b in (0.05, 0.10, 0.20, 0.30):
        fc = croston_family(TRAIN_END, a, b)
        for name, vec in fc.items():
            if name != "tsb" and b != 0.05:
                continue         
            m = evaluate(valid, pd.Series(broadcast(vec, valid), index=valid.index),
                         v_scale, name)["MASE"]
            if name not in best or m < best[name][0]:
                best[name] = (m, a, b)

for name, (m, a, b) in best.items():
    extra = f", beta={b}" if name == "tsb" else ""
    print(f"  {name:9} best valid MASE {m:.4f}  (alpha={a}{extra})")

# test
print("\n=== Croston family on TEST, tuned params ===")
for name, (_, a, b) in best.items():
    preds[name] = broadcast(croston_family(VALID_END, a, b)[name], ev)

daily_7 = score(ev["h"] <= H_DECISION, f"daily, days 1-{H_DECISION} (decision week)")
daily_28 = score(ev["h"] <= H_COMPARE, f"daily, days 1-{H_COMPARE} (M5 comparable)")

print("\n=== MASE by demand class, days 1-28 ===")
for r in daily_28:
    if "by_class" in r:
        print(f"\n{r['model']}:")
        print(r["by_class"].to_string(float_format=lambda x: f"{x:.4f}"))

# GLOBAL LIGHTGBM
FEATS = [c for c in p.columns if c.startswith(("lag_", "roll_", "days_since",
                                               "price", "is_", "has_event",
                                               "wday", "month"))]


LEAK = ["sales"]                                   
IDS = ["item_id", "store_key", "d", "date", "wm_yr_wk", "split", "year"]
STATS = ["adi", "cv2", "in_life"]                  
FEATS = [c for c in FEATS if c not in LEAK + IDS + STATS]
print(f"\nfeatures ({len(FEATS)}): {FEATS}")

tr = p[(p["split"] == "train") & (p["in_life"] == 1)]
va = p[(p["split"] == "valid") & (p["in_life"] == 1)]
print(f"train {len(tr):,} rows   valid {len(va):,} rows")

params = dict(objective="l1", metric="l1", learning_rate=0.05,
              num_leaves=127, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              verbosity=-1, num_threads=-1, seed=42)

model = lgb.train(
    params,
    lgb.Dataset(tr[FEATS], tr["sales"]),
    num_boost_round=2000,
    valid_sets=[lgb.Dataset(va[FEATS], va["sales"])],
    callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)],
)
print(f"best iteration: {model.best_iteration}")

preds["lightgbm"] = np.clip(model.predict(ev[FEATS]), 0, None)

print("\n=== with LightGBM ===")
daily_7 = score(ev["h"] <= H_DECISION, f"daily, days 1-{H_DECISION} (decision week)")
daily_28 = score(ev["h"] <= H_COMPARE, f"daily, days 1-{H_COMPARE} (M5 comparable)")

z = ev["sales"] == 0
pz, ps = preds["lightgbm"][z.to_numpy()].mean(), preds["lightgbm"][~z.to_numpy()].mean()
print(f"\nleak probe — mean prediction on zero days {pz:.4f}, "
      f"selling days {ps:.4f}, ratio {ps/pz:.2f}")
print("  (a large ratio means the model can see the answer)")

print("\n=== feature importance (gain) ===")
imp = pd.DataFrame({"feature": FEATS,
                    "gain": model.feature_importance("gain")})
imp["share"] = imp["gain"] / imp["gain"].sum()
print(imp.sort_values("gain", ascending=False)
      .head(15).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

print("\n=== MASE by demand class, days 1-28 ===")
for r in daily_28:
    if r["model"] in ("lightgbm", "always_zero", "sba") and "by_class" in r:
        print(f"\n{r['model']}:")
        print(r["by_class"].to_string(float_format=lambda x: f"{x:.4f}"))
        

pd.DataFrame(preds).assign(**{c: ev[c].to_numpy() for c in KEY + ["d", "sales"]}) \
  .to_parquet(PROCESSED / f"baselines_{SCOPE or 'ALL'}.parquet", index=False)
print(f"\nsaved baselines")

pd.DataFrame(preds).assign(
    **{c: ev[c].to_numpy() for c in KEY + ["d", "sales", "price"]}
).to_parquet(PROCESSED / f"baselines_{SCOPE or 'ALL'}.parquet", index=False)
print(f"\nsaved forecasts (all models)")