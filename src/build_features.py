import numpy as np
import pandas as pd
from config import INTERIM, PROCESSED, SCOPE, SAFE_SHIFT

KEY = ["item_id", "store_key"]

panel = pd.read_parquet(INTERIM / f"panel_full_{SCOPE or 'ALL'}.parquet")
panel = panel.sort_values(KEY + ["d"], ignore_index=True)
print(f"loaded {len(panel):,} rows")

sales = panel["sales"].astype("float32").where(panel["in_life"] == 1)

g = sales.groupby([panel["item_id"], panel["store_key"]], observed=True)

# SHIFT BY THE HORIZON
prev = g.shift(SAFE_SHIFT)
gprev = prev.groupby([panel["item_id"], panel["store_key"]], observed=True)

# lags must all be >= SAFE_SHIFT
for lag in (SAFE_SHIFT, SAFE_SHIFT + 7, 364):
    panel[f"lag_{lag}"] = g.shift(lag).astype("float32")
    
for w in (7, 28):
    r = gprev.rolling(w, min_periods=max(2, w // 4))
    panel[f"roll_mean_{w}"] = r.mean().reset_index(level=[0, 1], drop=True).astype("float32")
    panel[f"roll_std_{w}"] = r.std().reset_index(level=[0, 1], drop=True).astype("float32")

panel["roll_sold_rate_28"] = (
    (prev > 0).astype("float32")
    .groupby([panel["item_id"], panel["store_key"]], observed=True)
    .rolling(28, min_periods=7).mean()
    .reset_index(level=[0, 1], drop=True).astype("float32")
)


sold_prev = (prev > 0).astype("float32").where(prev.notna())
day = panel["d"].astype("float32")

last_sale_day = (day - 1).where(sold_prev == 1)
last_sale_day = last_sale_day.groupby(
    [panel["item_id"], panel["store_key"]], observed=True
).ffill()
panel["days_since_sale"] = (day - last_sale_day).astype("float32")

panel["price"] = panel["sell_price"].astype("float32")

price_g = panel.groupby(KEY, observed=True)["price"]
panel["price_prev"] = price_g.shift(1).astype("float32")
panel["price_change"] = (panel["price"] / panel["price_prev"] - 1).astype("float32")

panel["price_vs_own_mean"] = (
    panel["price"] / price_g.transform(lambda s: s.shift(1).expanding().mean())
).astype("float32")

panel["is_weekend"] = panel["wday"].isin([1, 2]).astype("int8")

print("\n--- leakage probes ---")

feats = [c for c in panel.columns if c.startswith(
    ("lag_", "roll_", "days_since", "price", "is_")
)]
live = panel[panel["in_life"] == 1]
sold = live["sales"] > 0

print(f"\n{'feature':22} {'mean|zero':>10} {'mean|sold':>10} {'ratio':>8}")
for c in feats:
    a = live.loc[~sold, c].mean()
    b = live.loc[sold, c].mean()
    ratio = b / a if a and not np.isnan(a) else np.nan
    flag = "  <-- SUSPECT" if pd.notna(ratio) and (ratio > 5 or ratio < 0.2) else ""
    print(f"{c:22} {a:10.3f} {b:10.3f} {ratio:8.2f}{flag}")

assert panel["days_since_sale"].min() >= 1, \
    "days_since_sale went below 1 — it is reading today, not yesterday"

print("\ncoverage on in-life rows:")
for c in feats:
    print(f"  {c:22} {live[c].notna().mean():6.1%}")

print(f"\nmemory: {panel.memory_usage(deep=True).sum() / 1e6:.0f} MB")

PROCESSED.mkdir(parents=True, exist_ok=True)
out = PROCESSED / f"features_{SCOPE or 'ALL'}_s{SAFE_SHIFT}.parquet"
panel.to_parquet(out, index=False)
print(f"saved -> {out}")