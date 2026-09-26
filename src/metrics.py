import numpy as np
import pandas as pd

KEY = ["item_id", "store_key"]

def mase_scale(train_panel):
    tr = train_panel[train_panel["in_life"] == 1].sort_values(KEY + ["d"])
    diffs = tr.groupby(KEY, observed=True)["sales"].diff().abs()
    scale = diffs.groupby([tr["item_id"], tr["store_key"]], observed=True).mean()
    scale = scale.rename("scale").reset_index()

    dead = (scale["scale"] == 0) | scale["scale"].isna()
    if dead.any():
        print(f"  WARNING: {dead.sum():,} series have a zero/NaN scale "
              f"(never varied in train) - excluded from MASE")
    return scale[~dead]

def evaluate(eval_panel, preds, scale, name, by=None):
    df = eval_panel.copy()
    df["pred"] = preds if not isinstance(preds, str) else df[preds]
    df["abs_err"] = (df["sales"] - df["pred"]).abs()

    per = df.groupby(KEY, observed=True)["abs_err"].mean().rename("mae").reset_index()
    per = per.merge(scale, on=KEY, how="inner")
    per["mase"] = per["mae"] / per["scale"]

    out = {
        "model": name,
        "MASE": per["mase"].mean(),           
        "MASE_median": per["mase"].median(),  
        "MAE": df["abs_err"].mean(),          
        "RMSE": np.sqrt(((df["sales"] - df["pred"]) ** 2).mean()),
        "bias": (df["pred"] - df["sales"]).mean(),
        "n_series": len(per),
    }

    if by is not None:
        cls = df.groupby(KEY, observed=True)[by].first().rename(by).reset_index()
        per = per.merge(cls, on=KEY, how="left")
        out["by_class"] = per.groupby(by, observed=True)["mase"].agg(["mean", "size"])

    return out

def report(results):
    t = pd.DataFrame([{k: v for k, v in r.items() if k != "by_class"}
                      for r in results])
    return t.sort_values("MASE").to_string(index=False,
                                           float_format=lambda x: f"{x:.4f}")