"""SHAP explanations, per recommendation.

Operators override a number with no reason attached. That is the entire
justification for this file.

SHAP shows how each feature influenced the MODEL'S OUTPUT. It does not
prove cause and effect: a promotion contributing to a higher forecast does
not establish that the promotion caused sales to rise. Wording throughout
is deliberately "associated with", never "caused".
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
from config import PROCESSED, REPORTS, SCOPE, SAFE_SHIFT, TEST_ORIGIN, TEST_END,TRAIN_END, VALID_END

TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"
KEY = ["item_id", "store_key"]
ALPHA = 0.95
COVER = 7

# Correlated features are GROUPED before being turned into words. SHAP
# divides credit between related features, so lag_8 and roll_mean_7 each
# get a slice of what is really one signal. Summing within a group makes
# the attribution stable and the language natural.
GROUPS = {
    "recent sales level":      ["lag_8", "lag_15", "lag_28", "lag_35",
                                "roll_mean_7", "roll_mean_28"],
    "how often it sells":      ["roll_sold_rate_28", "days_since_sale"],
    "how variable demand is":  ["roll_std_7", "roll_std_28"],
    "the same period last year": ["lag_364"],
    "price":                   ["price", "price_prev", "price_change",
                                "price_vs_own_mean"],
    "the calendar":            ["wday", "month", "is_weekend", "is_snap",
                                "has_event"],
}

p = pd.read_parquet(PROCESSED / f"panel_{TAG}.parquet")
p = p.sort_values(KEY + ["d"], ignore_index=True)

FEATS = [c for c in p.columns if c.startswith(
    ("lag_", "roll_", "days_since", "price", "is_", "has_event",
     "wday", "month"))]
FEATS = [c for c in FEATS if c != "in_life"]
# Accumulate in place. Seven simultaneous 59m-row temporaries is several
# gigabytes, and in_life is int8 which shift promotes to float64.
n_all = len(p)
gs = p.groupby(KEY, observed=True)["sales"]
gl = p.groupby(KEY, observed=True)["in_life"]
y7 = np.zeros(n_all, dtype="float32")
have = np.ones(n_all, dtype=bool)
live_fwd = np.zeros(n_all, dtype="int8")
for k in range(1, COVER + 1):
    s = gs.shift(-k)
    have &= s.notna().to_numpy()
    y7 += s.fillna(0).to_numpy("float32")
    l = gl.shift(-k)
    live_fwd += l.fillna(0).to_numpy("int8")
    del s, l
p["y7"] = y7
p["usable"] = have & (live_fwd == COVER) & (p["in_life"] == 1).to_numpy()
del y7, have, live_fwd, gs, gl

NEED = FEATS + ["y7"]
tr = p.loc[(p["usable"] & (p["d"] <= TRAIN_END - COVER)).to_numpy(), NEED]
va = p.loc[(p["usable"] & (p["d"] > TRAIN_END)
            & (p["d"] <= VALID_END - COVER)).to_numpy(), NEED]

print(f"training the alpha={ALPHA} model ({len(tr):,} rows) ...")
model = lgb.train(
    dict(objective="quantile", alpha=ALPHA, metric="quantile",
         learning_rate=0.10, num_leaves=63, min_data_in_leaf=100,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
         verbosity=-1, num_threads=-1, seed=42),
    lgb.Dataset(tr[FEATS], tr["y7"]), num_boost_round=600,
    valid_sets=[lgb.Dataset(va[FEATS], va["y7"])],
    callbacks=[lgb.early_stopping(50, verbose=False)])

# ONE decision day, not four. A planner interrogates this week's plan, not
# four weeks at once — and the explanation stage is a demonstration of the
# method, not a headline figure. This cuts SHAP and the retrieval corpus
# by a factor of four.
origins = [TEST_ORIGIN - 1]


# Only the columns needed downstream. `p[mask]` copies all 30-odd columns
# of the panel; at 122,000 rows that is survivable, but the SHAP call below
# then works on a wider frame than it needs.
dec = p.loc[(p["d"].isin(origins) & (p["in_life"] == 1)).to_numpy(),
            KEY + ["d", "y7"] + FEATS].copy()
print(f"explaining {len(dec):,} recommendations "
      f"({len(origins)} decisions x {dec.groupby(KEY, observed=True).ngroups:,} series)")

dec["target_stock"] = np.clip(model.predict(dec[FEATS]), 0, None)

# ---- SHAP
print("computing SHAP values ...")
expl = shap.TreeExplainer(model)
sv = expl.shap_values(dec[FEATS])
base = expl.expected_value
print(f"  base value (average prediction): {base:.3f}")

# collapse to groups
gv = {}
for name, cols in GROUPS.items():
    ix = [FEATS.index(c) for c in cols if c in FEATS]
    gv[name] = sv[:, ix].sum(axis=1) if ix else np.zeros(len(dec))
G = pd.DataFrame(gv, index=dec.index)


# ============================================ global: what matters overall
print("\n=== global importance (mean |SHAP|, grouped) ===")
glob = G.abs().mean().sort_values(ascending=False)
glob_pct = 100 * glob / glob.sum()
for k, v in glob.items():
    print(f"  {k:28} {v:7.3f}   {glob_pct[k]:5.1f}%")

print("""
  Mishra et al. (2026) find that a global explanation can hide differences
  between products — the same factor may act differently on each. Local
  explanations follow.
""")


# ============================================ local: why THIS line
def phrase(name, shap_val, row):
    """One clause of plain language. 'Associated with', never 'caused'."""
    direction = "raising" if shap_val > 0 else "lowering"
    detail = {
        "recent sales level": f"it has sold {row['roll_mean_7'] * 7:.1f}/week recently",
        "how often it sells": (f"it last sold {row['days_since_sale']:.0f} days ago"
                               if row["days_since_sale"] > 14
                               else f"it sells on {row['roll_sold_rate_28']:.0%} of days"),
        "how variable demand is": "demand has been erratic"
                                  if row["roll_std_28"] > row["roll_mean_28"]
                                  else "demand has been steady",
        "the same period last year": f"it sold {row['lag_364']:.0f} on this day last year",
        "price": (f"the price moved {row['price_change']:+.0%}"
                  if abs(row.get("price_change", 0)) > 0.01
                  else f"it is priced at {row['price']:.2f}"),
        "the calendar": ("it is a SNAP day" if row.get("is_snap", 0) == 1
                         else "it is a weekend" if row.get("is_weekend", 0) == 1
                         else "a calendar event falls in the window"
                         if row.get("has_event", 0) == 1
                         else "of the day of week"),
    }[name]
    return f"{detail} ({direction} the target by {abs(shap_val):.1f})"


def explain_row(i):
    s = G.loc[i]
    row = dec.loc[i]
    top = s.abs().sort_values(ascending=False).head(3).index
    clauses = [phrase(k, s[k], row) for k in top if abs(s[k]) > 0.01]
    return "; ".join(clauses) if clauses else "no single factor dominates"


dec["explanation"] = [explain_row(i) for i in dec.index]
for k in GROUPS:
    dec[f"shap_{k.replace(' ', '_')}"] = G[k]
dec["shap_base"] = base

out_cols = KEY + ["d", "target_stock", "y7", "price", "explanation"] + \
           [c for c in dec.columns if c.startswith("shap_")]
dec[out_cols].to_csv(REPORTS / f"explanations_{TAG}.csv", index=False)


# ============================================ a worked example
print("=== five recommendations, explained ===")
sample = pd.concat([
    dec.nlargest(2, "target_stock"),
    dec[dec["target_stock"].between(5, 20)].sample(2, random_state=42),
    dec.nsmallest(1, "target_stock"),
])
for _, r in sample.iterrows():
    print(f"\n  {r['item_id']} @ {r['store_key']}, day {r['d']}")
    print(f"    target stock for the next 7 days: {r['target_stock']:.0f} units")
    print(f"    (average across all series is {base:.1f})")
    print(f"    because {r['explanation']}")
    print(f"    [actual demand turned out to be {r['y7']:.0f}]")

print(f"""
--- WHAT THESE EXPLANATIONS DO AND DO NOT CLAIM ---
They describe how observed features influenced the MODEL'S OUTPUT.

They do NOT establish causation. A price change contributing to a higher
target does not show that the price change would cause demand to rise.

Contributions are reported for GROUPS of related features, not individual
ones, because SHAP splits credit between correlated inputs and the
individual attributions are unstable.

saved -> {REPORTS / f'explanations_{TAG}.csv'}
""")