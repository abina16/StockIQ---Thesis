import pandas as pd
from config import RAW, INTERIM, SCOPE, N_DAYS, TOTAL_UNITS_ALL, REPORTS

D_COLS = [f"d_{i}" for i in range(1, N_DAYS + 1)] #daily sales column (d_1 to d_1941)
ID_COLS = ["item_id", "store_id", "state_id", "cat_id"]

print("reading sales_train_evaluation.csv ...")
sales = pd.read_csv(
    RAW / "sales_train_evaluation.csv",
    usecols=ID_COLS + D_COLS,
    dtype={c: "int16" for c in D_COLS},
)

file_units = int(sales[D_COLS].to_numpy().sum())
print(f"units in raw file : {file_units:,}")
assert file_units == TOTAL_UNITS_ALL, "raw file does not match Phase 0 count"

# Selects which category to analyse
if SCOPE:
    sales = sales[sales["cat_id"] == SCOPE].copy()
print(f"scope             : {SCOPE or 'ALL'}  ({len(sales):,} series)")

expected_units = int(sales[D_COLS].to_numpy().sum())
print(f"units in scope    : {expected_units:,}")

#Creates a combined store key
sales["store_key"] = sales["state_id"] + "::" + sales["store_id"]
sales["item_id"] = sales["item_id"].astype("category")
sales["store_key"] = sales["store_key"].astype("category")

# Convert sales data to long format
print("melting ...")
panel = sales.melt(
    id_vars=["item_id", "store_key"],
    value_vars=D_COLS,
    var_name="d",
    value_name="sales",
)

day_num = {c: i for i, c in enumerate(D_COLS, start=1)}
panel["d"] = (
    panel["d"].astype("category").cat.rename_categories(day_num).astype("int16")
)
panel = panel.sort_values(["item_id", "store_key", "d"], ignore_index=True)


# Verify and save
print("\ndtypes:")
print(panel.dtypes)
print(f"\nrows              : {len(panel):,}")
print(f"memory            : {panel.memory_usage(deep=True).sum() / 1e6:.0f} MB")
print(f"\n{panel.head()}")

assert len(panel) > 0, "panel is empty - check SCOPE in config.py"

panel_units = int(panel["sales"].sum())
print(f"\nunits in panel    : {panel_units:,}")
assert panel_units == expected_units, "MELT LOST OR DUPLICATED UNITS"

expected_rows = len(sales) * N_DAYS
assert len(panel) == expected_rows, f"expected {expected_rows:,} rows"

print(f"zero rate (raw)   : {(panel['sales'] == 0).mean():.1%}")

INTERIM.mkdir(parents=True, exist_ok=True)
out = INTERIM / f"panel_{SCOPE or 'ALL'}.parquet"
panel.to_parquet(out, index=False)
print(f"\nsaved -> {out}")

print("\njoining calendar ...")

cal = pd.read_csv(
    RAW / "calendar.csv",
    usecols=["date", "d", "wm_yr_wk", "wday", "month", "year",
             "event_name_1", "event_type_1", "snap_CA", "snap_TX", "snap_WI"],
    parse_dates=["date"],
)

cal["d"] = cal["d"].str.removeprefix("d_").astype("int16")
print(f"calendar rows     : {len(cal):,}  ->  trimming to d <= {N_DAYS}")
cal = cal[cal["d"] <= N_DAYS]

snap = cal.melt(
    id_vars="d",
    value_vars=["snap_CA", "snap_TX", "snap_WI"],
    var_name="state_id",
    value_name="is_snap",
)
snap["state_id"] = snap["state_id"].str.removeprefix("snap_")
snap["is_snap"] = snap["is_snap"].astype("int8")

cal = cal.drop(columns=["snap_CA", "snap_TX", "snap_WI"])
before = len(panel)

panel = panel.merge(cal, on="d", how="left", validate="many_to_one")

panel["state_id"] = panel["store_key"].astype(str).str.split("::").str[0]
panel = panel.merge(snap, on=["d", "state_id"], how="left", validate="many_to_one")
panel = panel.drop(columns="state_id")

panel["wm_yr_wk"] = panel["wm_yr_wk"].astype("int16")
panel["wday"] = panel["wday"].astype("int8")
panel["month"] = panel["month"].astype("int8")
panel["year"] = panel["year"].astype("int16")


assert len(panel) == before, f"join changed rows: {before:,} -> {len(panel):,}"
assert panel["date"].notna().all(), "some days got no calendar row"
assert panel["is_snap"].notna().all(), "some rows got no SNAP flag"

panel["has_event"] = panel["event_name_1"].notna().astype("int8")
panel["event_name_1"] = panel["event_name_1"].astype("category")
panel["event_type_1"] = panel["event_type_1"].astype("category")

print(f"\ndate range        : {panel['date'].min().date()} -> {panel['date'].max().date()}")
print(f"rows              : {len(panel):,}")
print(f"memory            : {panel.memory_usage(deep=True).sum() / 1e6:.0f} MB")
print(f"\n{panel.head()}")

print(f"\nSNAP day share    : {panel['is_snap'].mean():.1%}")
print("mean sales by SNAP flag:")
print(panel.groupby("is_snap", observed=True)["sales"].mean().round(3))

#The placebo test on SNAP
cats = panel["item_id"].cat.categories
short = pd.Categorical([c.split("_")[0] for c in cats])
panel["_cat"] = pd.Categorical.from_codes(
    short.codes[panel["item_id"].cat.codes.to_numpy()],
    categories=short.categories)

t = (panel.groupby(["_cat", "is_snap"], observed=True)["sales"]
          .mean().unstack())
t.columns = ["non_SNAP", "SNAP"]
t["lift_pct"] = 100 * (t["SNAP"] / t["non_SNAP"] - 1)
overall = panel.groupby("is_snap", observed=True)["sales"].mean()
t.loc["ALL"] = [overall[0], overall[1],
                100 * (overall[1] / overall[0] - 1)]

print("\nSNAP lift by category — the placebo test:")
print(t.to_string(float_format=lambda x: f"{x:.3f}"))
panel = panel.drop(columns="_cat")

out = INTERIM / f"panel_cal_{SCOPE or 'ALL'}.parquet"
panel.to_parquet(out, index=False)
print(f"\nsaved -> {out}")

print("\njoining prices ...")
prices = pd.read_csv(RAW / "sell_prices.csv")
prices = prices[prices["item_id"].isin(panel["item_id"].cat.categories)]

prices["store_key"] = (
    prices["store_id"].str.split("_").str[0] + "::" + prices["store_id"]
)

prices["item_id"] = pd.Categorical(
    prices["item_id"], categories=panel["item_id"].cat.categories
)
prices["store_key"] = pd.Categorical(
    prices["store_key"], categories=panel["store_key"].cat.categories
)
prices["wm_yr_wk"] = prices["wm_yr_wk"].astype("int16")
prices["sell_price"] = prices["sell_price"].astype("float32")

before = len(panel)
panel = panel.merge(
    prices[["item_id", "store_key", "wm_yr_wk", "sell_price"]],
    on=["item_id", "store_key", "wm_yr_wk"],
    how="left",
    validate="many_to_one",
)
assert len(panel) == before, f"price join changed rows: {before:,} -> {len(panel):,}"

first_priced = (
    panel.loc[panel["sell_price"].notna()]
    .groupby(["item_id", "store_key"], observed=True)["d"]
    .min()
    .rename("first_d")
    .reset_index()
)

panel = panel.merge(first_priced, on=["item_id", "store_key"], how="left")
panel["in_life"] = (panel["d"] >= panel["first_d"]).fillna(False).astype("int8")
panel = panel.drop(columns="first_d")

n_series = len(first_priced)
never = panel["item_id"].nunique() * panel["store_key"].nunique() - n_series

pre = int((panel["in_life"] == 0).sum())
gap = int(((panel["in_life"] == 1) & panel["sell_price"].isna()).sum())
live = int((panel["in_life"] == 1).sum())

print(f"\nseries with a price ever : {n_series:,}   (never priced: {never:,})")
print(f"rows total               : {len(panel):,}")
print(f"  pre-launch (in_life=0) : {pre:,}   ({pre/len(panel):.1%})")
print(f"  in life                : {live:,}   ({live/len(panel):.1%})")
print(f"    of which no price    : {gap:,}   ({gap/live:.2%})  <- interior gaps")

print(f"\nzero rate, ALL rows      : {(panel['sales'] == 0).mean():.1%}")
in_life = panel.loc[panel["in_life"] == 1, "sales"]
print(f"zero rate, IN-LIFE rows  : {(in_life == 0).mean():.1%}   <- the honest one")

pre_sales = int(panel.loc[panel["in_life"] == 0, "sales"].sum())
print(f"units sold PRE-launch    : {pre_sales:,}   (want 0 or near it)")

REPORTS.mkdir(parents=True, exist_ok=True)
first_priced.to_csv(REPORTS / f"life_windows_{SCOPE or 'ALL'}.csv", index=False)

out = INTERIM / f"panel_full_{SCOPE or 'ALL'}.parquet"
panel.to_parquet(out, index=False)
print(f"\nsaved -> {out}")