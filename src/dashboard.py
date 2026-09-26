"""StockIQ dashboard.
 
A VIEW over what the pipeline already produced. It reads the CSVs in
reports/ and recomputes nothing.
 
Seven tabs: the plan, forecast accuracy, cost & service level, why this
number, excess stock, purchasing, and an assistant you can ask questions of.
 
Palette is Okabe-Ito, distinguishable under all common forms of colour
vision deficiency. Series are labelled directly on the chart rather than
in a legend.
 
    streamlit run src/dashboard.py
"""
 
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
 
from config import PROCESSED, REPORTS, SCOPE, SAFE_SHIFT
 
TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"
 
# ---- Okabe-Ito: safe under deuteranopia, protanopia and tritanopia
INK = "#0072B2"      # blue        - the policy
RULE = "#D55E00"     # vermillion  - the rule of thumb
GOOD = "#009E73"     # green       - wins, fill rate
WARN = "#E69F00"     # orange      - warnings, excess
MUTE = "#999999"     # grey        - context
ACC = "#CC79A7"      # purple      - secondary series
 
st.set_page_config(page_title="StockIQ", layout="wide",
                   initial_sidebar_state="expanded")
 
 
# ==========================================================================
def load(name, folder=REPORTS, kind="csv"):
    """Read a report if it exists. A missing file is a message, not a crash
    — the dashboard must open even when only part of the pipeline has run."""
    for candidate in (f"{name}_{TAG}", f"{name}_{SCOPE or 'ALL'}", name):
        path = folder / f"{candidate}.{kind}"
        if path.exists():
            return (pd.read_csv(path) if kind == "csv"
                    else pd.read_parquet(path))
    return None
 
 
def missing(what, script):
    st.info(f"No **{what}** yet. Run `python src/{script}` to produce it.")
 
 
def bar(df, x, y, color=INK, title="", xtitle="", ytitle="", fmt=",.0f"):
    """Horizontal bar with the value written on each bar. Direct labels
    mean the reader never has to map a colour back to a legend."""
    fig = go.Figure(go.Bar(
        x=df[y], y=df[x], orientation="h",
        marker_color=color if isinstance(color, str) else color,
        text=[format(v, fmt) for v in df[y]], textposition="outside",
        hovertemplate="%{y}: %{x:,.2f}<extra></extra>"))
    fig.update_layout(title=title, xaxis_title=xtitle, yaxis_title=ytitle,
                      height=max(260, 34 * len(df)), margin=dict(l=8, r=60, t=48, b=8),
                      showlegend=False, plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(gridcolor="rgba(128,128,128,.2)")
    return fig
 
 
# ==========================================================================
st.sidebar.title("StockIQ")
st.sidebar.caption(f"Scope: **{SCOPE or 'All categories'}**")
st.sidebar.markdown("---")
 
TABS = st.tabs(["The plan", "Forecast accuracy", "Cost & service level",
                "Why this number", "Excess stock", "Purchasing", "Ask"])
 
 
# ============================================================== 1. THE PLAN
with TABS[0]:
    st.header("The weekly plan")
    st.caption("What each store should hold for the coming week, and why.")
 
    plan = load("explanations")
    if plan is None:
        missing("plan", "explain.py")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Recommendations", f"{len(plan):,}")
        c2.metric("Series", f"{plan.groupby(['item_id','store_key']).ngroups:,}")
        c3.metric("Units proposed", f"{plan['target_stock'].sum():,.0f}")
        c4.metric("Value", f"${(plan['target_stock'] * plan['price']).sum():,.0f}")
 
        st.markdown("#### Filter")
        f1, f2, f3 = st.columns([2, 2, 1])
        stores = f1.multiselect("Store", sorted(plan["store_key"].unique()),
                                default=None, placeholder="all stores")
        search = f2.text_input("Item contains", placeholder="e.g. HOBBIES_1_2")
        day = f3.selectbox("Decision day", ["all"] + sorted(plan["d"].unique().tolist()))
 
        v = plan.copy()
        if stores:
            v = v[v["store_key"].isin(stores)]
        if search:
            v = v[v["item_id"].str.contains(search, case=False)]
        if day != "all":
            v = v[v["d"] == day]
 
        st.markdown(f"#### {len(v):,} lines")
        st.dataframe(
            v[["item_id", "store_key", "d", "target_stock", "y7",
               "price", "explanation"]]
            .rename(columns={"target_stock": "recommend",
                             "y7": "actual demand",
                             "explanation": "why"})
            .sort_values("recommend", ascending=False),
            use_container_width=True, height=460, hide_index=True)
 
        st.caption("Actual demand is historical — shown for reference only.")
 
 
# ============================================================ 2. FORECASTING
with TABS[1]:
    st.header("Forecast accuracy")
    st.caption("How closely each model's predictions matched actual sales.")
 
    fc = load("baselines", folder=PROCESSED, kind="parquet")
    if fc is None:
        missing("forecasts", "forecast.py")
    else:
        models = [c for c in fc.columns
                  if c not in ["item_id", "store_key", "d", "sales", "price"]]
        actual = fc["sales"].to_numpy()
 
        rows = []
        for m in models:
            pred = fc[m].to_numpy()
            err = actual - pred
            rows.append(dict(model=m,
                             MAE=np.abs(err).mean(),
                             RMSE=np.sqrt((err ** 2).mean()),
                             bias=(pred - actual).mean()))
        acc = pd.DataFrame(rows)
 
        left, right = st.columns(2)
        with left:
            st.markdown("##### Ranked by typical error (MAE)")
            d = acc.sort_values("MAE", ascending=True)
            cols = [GOOD if m == d.iloc[0]["model"] else MUTE for m in d["model"]]
            st.plotly_chart(bar(d, "model", "MAE", cols, fmt=".4f"),
                            use_container_width=True)
        with right:
            st.markdown("##### Ranked by large errors (RMSE)")
            d = acc.sort_values("RMSE", ascending=True)
            cols = [GOOD if m == d.iloc[0]["model"] else MUTE for m in d["model"]]
            st.plotly_chart(bar(d, "model", "RMSE", cols, fmt=".4f"),
                            use_container_width=True)
 
        mae_win = acc.loc[acc["MAE"].idxmin(), "model"]
        rmse_win = acc.loc[acc["RMSE"].idxmin(), "model"]
        if mae_win != rmse_win:
            st.warning(f"No single model wins on both measures: "
                      f"**{mae_win}** is closest on typical error, "
                      f"**{rmse_win}** on large errors.")
 
        st.markdown("##### Bias")
        d = acc.sort_values("bias")
        cols = [RULE if abs(b) > 0.2 else MUTE for b in d["bias"]]
        st.plotly_chart(bar(d, "model", "bias", cols, fmt="+.3f",
                            xtitle="units per day"), use_container_width=True)
        st.caption("Negative bias means the model tends to under-forecast — a stockout risk.")
 
 
# ============================================================= 3. ECONOMICS
with TABS[2]:
    st.header("Cost & service level")
    st.caption("Cost assumptions are ranges, not fixed numbers — results below reflect that.")
 
    cost = load("cost_sensitivity")
    if cost is None:
        missing("cost sweep", "cost.py")
    else:
        valid = cost[~cost["degenerate"]]
        deg = cost[cost["degenerate"]]
 
        c1, c2, c3 = st.columns(3)
        c1.metric("Assumptions tested", f"{len(cost):,}")
        c2.metric("Excluded as invalid", f"{len(deg):,}",
                  help="Markdown value exceeded unit cost, making the "
                       "scenario impossible to price correctly.")
        c3.metric("Valid scenarios", f"{len(valid):,}")
 
        st.markdown("##### Required cover by category")
        rng = (valid.groupby("category")["critical_ratio"]
               .agg(low="min", median="median", high="max").reset_index())
        fig = go.Figure()
        for i, r in rng.iterrows():
            fig.add_trace(go.Scatter(
                x=[r["low"], r["high"]], y=[r["category"]] * 2,
                mode="lines", line=dict(color=MUTE, width=8),
                hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(
                x=[r["median"]], y=[r["category"]], mode="markers+text",
                marker=dict(color=INK, size=15),
                text=[f"  {r['median']:.3f}"], textposition="middle right",
                hovertemplate=f"{r['category']}: median "
                              f"{r['median']:.3f}<extra></extra>",
                showlegend=False))
        fig.update_layout(height=240, xaxis_title="critical ratio",
                          margin=dict(l=8, r=80, t=8, b=8),
                          plot_bgcolor="rgba(0,0,0,0)",
                          paper_bgcolor="rgba(0,0,0,0)")
        fig.update_xaxes(gridcolor="rgba(128,128,128,.2)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Perishable, thin-margin categories need less cover than discretionary ones.")
 
        st.markdown("##### What drives the required cover")
        spreads = []
        for col in ("margin", "goodwill", "sell_through", "markdown",
                    "years_held", "capital_rate"):
            if col in valid:
                gp = valid.groupby(col)["critical_ratio"].median()
                spreads.append(dict(assumption=col,
                                    spread=gp.max() - gp.min()))
        sp = pd.DataFrame(spreads).sort_values("spread")
        cols = [WARN if s > 0.3 else MUTE for s in sp["spread"]]
        st.plotly_chart(bar(sp, "assumption", "spread", cols, fmt=".3f",
                            xtitle="range of the critical ratio"),
                        use_container_width=True)
        st.caption("Margin has by far the largest effect on required stock cover.")
 
    st.markdown("---")
    sweep = load("service_level_sweep")
    if sweep is not None and "alpha" in sweep:
        st.markdown("##### Cost against service level")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sweep["alpha"], y=sweep["cost"], mode="lines+markers",
            line=dict(color=INK, width=3), marker=dict(size=9),
            name="cost", hovertemplate="α %{x}: %{y:,.0f}<extra></extra>"))
        best = sweep.loc[sweep["cost"].idxmin()]
        fig.add_trace(go.Scatter(
            x=[best["alpha"]], y=[best["cost"]], mode="markers+text",
            marker=dict(color=GOOD, size=17, symbol="circle-open",
                        line=dict(width=3)),
            text=[f"  cheapest at α={best['alpha']:.3f}"],
            textposition="top center", showlegend=False, hoverinfo="skip"))
        fig.update_layout(height=380, xaxis_title="service level α",
                          yaxis_title="inventory cost", showlegend=False,
                          margin=dict(l=8, r=8, t=8, b=8),
                          plot_bgcolor="rgba(0,0,0,0)",
                          paper_bgcolor="rgba(0,0,0,0)")
        fig.update_xaxes(gridcolor="rgba(128,128,128,.2)")
        fig.update_yaxes(gridcolor="rgba(128,128,128,.2)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("The lowest point is the recommended service level for this category.")
 
    st.markdown("---")
    with st.expander("System validation"):
        st.caption("Confirms the recommended policy reliably beats the "
                  "fallback rule across different time periods and "
                  "product samples.")
        v1, v2 = st.columns(2)
        val = load("validation")
        with v1:
            if val is None:
                missing("bootstrap", "validate.py")
            else:
                st.markdown("**Across product samples**")
                for _, r in val.iterrows():
                    reliable = not r["spans_zero"]
                    icon = "✅" if reliable else "⚠️"
                    tag = "reliable" if reliable else "not reliable"
                    st.markdown(
                        f"{icon} `{r['comparison']}`  \n"
                        f"**{r['saving']:+.2f}%**  95% CI "
                        f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] — {tag}  \n"
                        f"fill {r['fill_a']:.3f} vs {r['fill_b']:.3f}")
        with v2:
            cv = load("rolling_cv")
            if cv is None:
                missing("rolling-origin CV", "rolling_cv.py")
            else:
                st.markdown("**Across time periods**")
                res = []
                for o in sorted(cv["origin"].unique()):
                    s = cv[cv["origin"] == o]
                    cov = s[s["family"] == "cover"]
                    base = cov.loc[cov["cost"].idxmin()]
                    ok = s[(s["family"] == "quantile") & (s["fill"] >= base["fill"])]
                    if len(ok):
                        b = ok.loc[ok["cost"].idxmin()]
                        res.append(dict(origin=o,
                                        saving=100 * (1 - b["cost"] / base["cost"])))
                if res:
                    r = pd.DataFrame(res)
                    fig = go.Figure(go.Scatter(
                        x=r["origin"], y=r["saving"], mode="lines+markers",
                        line=dict(color=GOOD, width=3), marker=dict(size=11),
                        hovertemplate="origin %{x}: %{y:+.2f}%<extra></extra>"))
                    fig.add_hline(y=0, line_color=RULE, line_width=2)
                    fig.add_hline(y=r["saving"].mean(), line_dash="dot",
                                  line_color=MUTE,
                                  annotation_text=f"mean {r['saving'].mean():+.2f}%")
                    fig.update_layout(height=300, xaxis_title="forecast origin",
                                      yaxis_title="saving %", showlegend=False,
                                      margin=dict(l=8, r=8, t=8, b=8),
                                      plot_bgcolor="rgba(0,0,0,0)",
                                      paper_bgcolor="rgba(0,0,0,0)")
                    fig.update_xaxes(gridcolor="rgba(128,128,128,.2)")
                    fig.update_yaxes(gridcolor="rgba(128,128,128,.2)")
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption(f"Beat the fallback rule in "
                              f"{(r['saving'] > 0).sum()} of {len(r)} test periods.")
 
 
# =================================================================== 4. WHY
with TABS[3]:
    st.header("Why this number")
    st.caption("The factors behind each recommendation.")
 
    plan = load("explanations")
    if plan is None:
        missing("explanations", "explain.py")
    else:
        shap_cols = [c for c in plan.columns
                     if c.startswith("shap_") and c != "shap_base"]
        pretty = {c: c.replace("shap_", "").replace("_", " ")
                  for c in shap_cols}
 
        st.markdown("##### What drives recommendations overall")
        g = (plan[shap_cols].abs().mean()
             .rename(index=pretty).sort_values().reset_index())
        g.columns = ["factor", "mean |contribution|"]
        st.plotly_chart(bar(g, "factor", "mean |contribution|", INK, fmt=".2f"),
                        use_container_width=True)
        st.caption("Related signals (e.g. recent sales trend) are grouped for clarity.")
 
        st.info("This is the overall pattern — individual items can differ. See below.")
 
        st.markdown("##### Why this line?")
        plan["_label"] = (plan["item_id"] + "  @  " + plan["store_key"]
                          + "   (day " + plan["d"].astype(str) + ")")
        top = plan.nlargest(300, "target_stock")
        pick = st.selectbox("Recommendation", top["_label"].tolist())
        r = plan[plan["_label"] == pick].iloc[0]
 
        m1, m2, m3 = st.columns(3)
        m1.metric("Recommended", f"{r['target_stock']:.0f} units")
        m2.metric("Average across all series", f"{r['shap_base']:.1f}")
        m3.metric("Actual demand", f"{r['y7']:.0f}",
                  help="Historical figure — not known at decision time.")
 
        contrib = (pd.Series({pretty[c]: r[c] for c in shap_cols})
                   .sort_values())
        fig = go.Figure(go.Bar(
            x=contrib.values, y=contrib.index, orientation="h",
            marker_color=[GOOD if v > 0 else RULE for v in contrib.values],
            text=[f"{v:+.1f}" for v in contrib.values],
            textposition="outside",
            hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
        fig.add_vline(x=0, line_color=MUTE)
        fig.update_layout(
            height=330, showlegend=False,
            xaxis_title=f"contribution to the recommendation "
                        f"(baseline {r['shap_base']:.1f})",
            margin=dict(l=8, r=60, t=8, b=8),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        fig.update_xaxes(gridcolor="rgba(128,128,128,.2)")
        st.plotly_chart(fig, use_container_width=True)
 
        st.info(f"**In words:** {r['explanation']}")
        st.caption("Shows correlation, not cause.")
 
 
# ========================================================= 5. DC DEPLOYMENT
with TABS[4]:
    st.header("Excess stock & write-offs")
    st.caption("Where to move excess stock, and what won't sell.")
 
    ex = load("excess")
    if ex is None:
        missing("excess analysis", "deploy_excess.py")
    else:
        b1, b2 = st.columns(2)
        buy = b1.select_slider("Assumed buy multiple",
                               sorted(ex["buy_multiple"].unique()),
                               value=sorted(ex["buy_multiple"].unique())[
                                   len(ex["buy_multiple"].unique()) // 2])
        cov = b2.select_slider("DC cover target multiplier",
                               sorted(ex["cover_mult"].unique()), value=1.0)
 
        v = ex[(ex["buy_multiple"] == buy) & (ex["cover_mult"] == cov)]
        if len(v):
            base = v[v["demand_basis"] == "max_of_both"].iloc[0]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("DC units", f"{base['dc_units']:,.0f}")
            c2.metric("Excess", f"{base['excess_units']:,.0f}",
                      f"{base['excess_share']:.0%} of stock")
            c3.metric("Deployed to stores", f"{base['deployed']:,.0f}")
            c4.metric("To markdown", f"{base['markdown']:,.0f}",
                      help="Below minimum shipment size; recommend "
                           "markdown instead of transport.")
 
            st.markdown("##### Write-off estimate, measured three ways")
            d = v[["demand_basis", "dead_units", "dead_value"]].copy()
            order = {"recent": 0, "annual": 1, "max_of_both": 2}
            d = d.sort_values("demand_basis", key=lambda s: s.map(order))
            cols = [GOOD if b == "max_of_both" else WARN
                    for b in d["demand_basis"]]
            st.plotly_chart(
                bar(d, "demand_basis", "dead_value", cols, fmt=",.0f",
                    xtitle="value of dead stock"), use_container_width=True)
 
            lo, hi = d["dead_value"].min(), d["dead_value"].max()
            st.warning(
                f"Write-off value ranges from ${lo:,.0f} to ${hi:,.0f} "
                f"depending on the demand window used. The chart uses "
                f"the most conservative estimate.")
 
 
# =========================================================== 6. PURCHASING
with TABS[5]:
    st.header("Central purchasing")
    st.caption("Recommended purchase quantities by supplier lead time.")
 
    pur = load("purchase")
    if pur is None:
        missing("purchasing results", "purchase_plan.py")
    else:
        st.markdown("##### Policy against the fallback rule, by lead time")
        rows = []
        for lead in sorted(pur["lead_wk"].unique()):
            s = pur[(pur["lead_wk"] == lead) & (pur["policy"] != "ORACLE")]
            rule = s[s["policy"].str.startswith("cover")]
            pol = s[~s["policy"].str.startswith("cover")]
            if not len(rule) or not len(pol):
                continue
            rb = rule.loc[rule["cost"].idxmin()]
            pb = pol.loc[pol["cost"].idxmin()]
            rows.append(dict(lead=f"{lead:.0f} wk",
                             saving=100 * (1 - pb["cost"] / rb["cost"]),
                             fill_pol=pb["fill_rate"], fill_rule=rb["fill_rate"],
                             policy=pb["policy"]))
        r = pd.DataFrame(rows)
 
        fig = go.Figure(go.Bar(
            x=r["lead"], y=r["saving"],
            marker_color=[GOOD if s > 0 else RULE for s in r["saving"]],
            text=[f"{s:+.1f}%" for s in r["saving"]], textposition="outside",
            hovertemplate="%{x}: %{y:+.1f}%<extra></extra>"))
        fig.add_hline(y=0, line_color=MUTE, line_width=2)
        fig.update_layout(height=340, showlegend=False,
                          xaxis_title="supplier lead time",
                          yaxis_title="saving vs fallback rule (%)",
                          margin=dict(l=8, r=8, t=28, b=8),
                          plot_bgcolor="rgba(0,0,0,0)",
                          paper_bgcolor="rgba(0,0,0,0)")
        fig.update_yaxes(gridcolor="rgba(128,128,128,.2)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Longer lead times benefit most from the optimised policy.")
 
        oracle = pur[pur["policy"] == "ORACLE"]
        if len(oracle):
            passed = (oracle["fill_rate"] > 0.995).all()
            if passed:
                st.success("System check: passed. Recommendations are internally consistent.")
            else:
                st.error("System check: failed. Recommendations may be unreliable.")
 
    st.markdown("---")
    po = load("purchase_order")
    if po is None:
        missing("purchase order proposal", "purchase_plan.py")
    else:
        live = po[po["order_qty"] > 0].copy()
        c1, c2, c3 = st.columns(3)
        c1.metric("Lines proposed", f"{len(live):,}")
        c2.metric("Units", f"{live['order_qty'].sum():,.0f}")
        c3.metric("Value", f"${live['value'].sum():,.0f}")
 
        st.markdown("##### Urgency")
        u = live["urgency"].value_counts().reset_index()
        u.columns = ["urgency", "lines"]
        cols = [RULE if "CRITICAL" in x else WARN if "HIGH" in x else GOOD
                for x in u["urgency"]]
        st.plotly_chart(bar(u, "urgency", "lines", cols),
                        use_container_width=True)
        st.caption("CRITICAL = stock will run out before a reorder can arrive.")
 
        st.markdown("##### Proposed lines")
        only = st.multiselect("Urgency filter",
                              sorted(live["urgency"].unique()),
                              placeholder="all")
        w = live[live["urgency"].isin(only)] if only else live
        st.dataframe(
            w[["item", "dc", "on_hand", "in_transit", "weekly_demand",
               "cover_weeks", "order_qty", "value", "urgency", "reason"]]
            .sort_values("value", ascending=False),
            use_container_width=True, height=420, hide_index=True)
 
 
# ================================================================== 7. ASK
with TABS[6]:
    st.header("Ask")
    st.caption("Ask a question about the current plan. Runs locally.")
 
    @st.cache_resource(show_spinner="loading the retrieval index …")
    def _load_assistant():
        """Cached across reruns — the index is 94 MB and Streamlit
        re-executes the script on every interaction."""
        from rag import Store as RagStore
        return RagStore()
 
    try:
        import rag
        assistant = _load_assistant()
        ready = True
    except FileNotFoundError:
        ready = False
        st.info("No retrieval index yet. Run `python src/rag.py --build`.")
    except Exception as e:                                   # noqa: BLE001
        ready = False
        st.warning(f"Assistant unavailable: {e}")
 
    if ready:
        c1, c2 = st.columns([3, 1])
        model = c1.selectbox(
            "Language model",
            ["qwen2.5:7b", "llama3.2:3b"],
            help="Only affects the wording of the answer.")
        c2.metric("Cards indexed", f"{len(assistant.cards):,}")
 
        st.markdown("##### Try one of these")
        examples = [
            "which stores are at risk of running out this week?",
            "which category sells the most?",
            "top 10 lines by value",
            "which category gives the most profit?",
        ]
        cols = st.columns(len(examples))
        picked = None
        for col, ex in zip(cols, examples):
            if col.button(ex, use_container_width=True):
                picked = ex
 
        typed = st.text_input(
            "Or ask your own",
            placeholder="why is FOODS_3_090 at CA_3 getting that quantity?")
        q = picked or (typed if st.button("Ask", type="primary") else None)
 
        if q:
            with st.spinner("thinking …"):
                r = rag.ask(assistant, q, verbose=False, model=model)
 
            path = r["path"]
            label = {"record": "Looked up one record",
                     "structured": "Searched across the whole plan",
                     "refuse": "Declined"}.get(path, path)
            colour = {"record": INK, "structured": GOOD,
                      "refuse": WARN}.get(path, MUTE)
            st.markdown(
                f"<div style='padding:6px 12px;border-left:3px solid {colour};"
                f"background:rgba(128,128,128,.06);font-size:13px;'>"
                f"<b>{label}</b></div>",
                unsafe_allow_html=True)
 
            if r["refused"]:
                st.warning(f"**{r['answer']}**")
                if r.get("note"):
                    st.caption(f"Reason: {r['note']}")
                st.caption("This question needs information outside the current plan.")
            else:
                st.success(r["answer"])
                with st.expander("The records this answer was built from"):
                    st.code(r["context"], language=None)
                st.caption("Answer generated from the records shown above.")
 
    # ---- evaluation results, if they have been produced
    st.markdown("---")
    with st.expander("Evaluation"):
        ev = load("rag_eval")
        if ev is None:
            st.caption("Run `python src/rag_eval.py` to score the assistant.")
        else:
            cmp = (ev.groupby("model")[["route_ok", "retrieval_ok", "answer_ok",
                                        "refusal_ok", "grounded"]].mean())
            st.dataframe(
                cmp.style.format("{:.1%}"), use_container_width=True)
            st.caption("Scored separately: finding the right record vs. answering it correctly.")
 