import itertools
import numpy as np
import pandas as pd
from config import REPORTS, MARGIN_SWEEP, GOODWILL_SWEEP, CAPITAL_RATE, EXCESS

rows = []
for cat, ex in EXCESS.items():
    grid = itertools.product(MARGIN_SWEEP[cat], GOODWILL_SWEEP,
                             ex["sell_through"], ex["markdown"],
                             ex["years_held"], CAPITAL_RATE)
    for margin, good, st, md, yrs, cap in grid:
        cost = 1 - margin
        underage = margin * (1 + good)          
        salvage = st * md                       
        capital = cost * cap * yrs               
        overage = cost - salvage + capital

        rows.append(dict(
            category=cat, margin=margin, goodwill=good, sell_through=st,
            markdown=md, years_held=yrs, capital_rate=cap,
            Cu=underage, Co=overage,
            critical_ratio=underage / (underage + overage) if overage > 0 else np.nan,
            degenerate=overage <= 0,
        ))

t = pd.DataFrame(rows)

deg = t[t["degenerate"]]
print(f"scenarios: {len(t):,}   degenerate: {len(deg):,} ({len(deg)/len(t):.1%})")
if len(deg):
    print("\nDEGENERATE (Co <= 0) — excluded, never reported as a result:")
    print(deg.groupby("category", observed=True)
            .agg(n=("Co", "size"), worst_Co=("Co", "min"))
            .to_string(float_format=lambda x: f"{x:.3f}"))

good = t[~t["degenerate"]]

print("\n=== critical ratio by category (valid scenarios only) ===")
print(good.groupby("category", observed=True)["critical_ratio"]
        .agg(n="size", low="min", median="median", high="max")
        .to_string(float_format=lambda x: f"{x:.3f}"))

print("\n=== effect of the goodwill assumption ===")
print(good.pivot_table(index="category", columns="goodwill",
                       values="critical_ratio", aggfunc="median")
        .to_string(float_format=lambda x: f"{x:.3f}"))

print("\n=== which assumption moves the ratio most? ===")
for col in ("margin", "goodwill", "sell_through", "markdown",
            "years_held", "capital_rate"):
    g = good.groupby(col, observed=True)["critical_ratio"].median()
    print(f"  {col:14} spread {g.max() - g.min():.3f}   "
          f"({g.min():.3f} -> {g.max():.3f})")

REPORTS.mkdir(parents=True, exist_ok=True)
t.to_csv(REPORTS / "cost_sensitivity.csv", index=False)