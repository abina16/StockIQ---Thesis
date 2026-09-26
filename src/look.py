"""Phase 0 — load the three M5 files and look at them. No pipeline code."""

import pandas as pd
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 12)


def rule(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ---------------------------------------------------------------- calendar
rule("calendar.csv")
cal = pd.read_csv(RAW / "calendar.csv")
print("shape:", cal.shape)
print("\ncolumns:", list(cal.columns))
print("\n", cal.head())
print("\ndate range:", cal["date"].min(), "->", cal["date"].max())
print("days with a named event:", cal["event_name_1"].notna().sum())
print("event types:", cal["event_type_1"].dropna().unique())
for c in ["snap_CA", "snap_TX", "snap_WI"]:
    print(f"{c}: {cal[c].sum()} days on, out of {len(cal)}")


# ------------------------------------------------------------- sell_prices
rule("sell_prices.csv")
prices = pd.read_csv(RAW / "sell_prices.csv")
print("shape:", prices.shape)
print("\n", prices.head())
print("\nunique items:", prices["item_id"].nunique())
print("unique stores:", prices["store_id"].nunique())
print("unique weeks:", prices["wm_yr_wk"].nunique())
print("price min / median / max: "
      f"{prices['sell_price'].min():.2f} / "
      f"{prices['sell_price'].median():.2f} / "
      f"{prices['sell_price'].max():.2f}")


# --------------------------------------------------- sales_train_evaluation
rule("sales_train_evaluation.csv")
sales = pd.read_csv(RAW / "sales_train_evaluation.csv")
id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
d_cols = [c for c in sales.columns if c.startswith("d_")]

print("shape:", sales.shape)
print("day columns:", len(d_cols), "|", d_cols[0], "->", d_cols[-1])
print("memory:", f"{sales.memory_usage(deep=True).sum() / 1e6:.0f} MB")
print("\n", sales[id_cols + d_cols[:4] + d_cols[-2:]].head())

print("\nseries:", len(sales))
for c in ["item_id", "store_id", "state_id", "cat_id", "dept_id"]:
    print(f"  unique {c}: {sales[c].nunique()}")

is_zero = sales[d_cols] == 0
print(f"\nRAW zero rate, all cells: {is_zero.values.mean():.1%}")
print("\nRAW zero rate by category:")
print(is_zero.mean(axis=1).groupby(sales["cat_id"]).mean().round(3))

print("\nunits sold, total:", f"{sales[d_cols].values.sum():,}")