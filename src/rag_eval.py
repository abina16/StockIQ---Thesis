"""Evaluating the assistant.
 
Chapter 3 (RQ5) requires retrieval accuracy and answer accuracy to be
scored SEPARATELY, and the reason is concrete rather than procedural: an
answer can sound entirely reasonable and still be wrong, because it was
generated from the right record and misread, or from the wrong record and
read correctly. One combined score cannot tell those apart, and they need
different fixes.
 
Five things are scored independently:
 
  ROUTING       did the question go down the right path at all?
  RETRIEVAL     was the correct record returned?
  ANSWER        does the answer contain the true value?
  REFUSAL       did it decline what it cannot know?
  GROUNDEDNESS  does every number in the answer appear in the context?
 
GROUND TRUTH IS COMPUTED FROM THE PLAN, never hardcoded. A hardcoded
expected value silently becomes wrong the next time the pipeline runs, and
the test then passes or fails for the wrong reason.
 
    python src/rag_eval.py
    python src/rag_eval.py --models llama3.2:3b qwen2.5:7b
"""
 
import argparse
import re
import numpy as np
import pandas as pd
from config import REPORTS, SCOPE, SAFE_SHIFT
from rag import Store, ask, route, OLLAMA_MODEL
 
TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"
 
 
def norm(s):
    """Compare numbers without being defeated by thousands separators or
    decimal places. '351,568' and '351568.0' are the same answer."""
    return re.sub(r"[,\s$]", "", str(s)).lower()
 
 
def contains(answer, expect):
    """Is the expected value present in the answer?

    Deliberately lenient on formatting and strict on the value. A stricter
    exact-match test would fail on '351,568 units' vs '351568', which is a
    formatting difference, not a wrong answer. A looser test would pass
    anything containing the digit 3.
    """
    a = norm(answer)
    forms = {norm(expect)}
    if _isnum(expect):
        # Strip separators BEFORE float(), not after — '30,490' is not a
        # float literal.
        v = float(str(expect).replace(",", ""))
        forms |= {norm(f"{v:,.0f}"), norm(f"{v:.0f}"), norm(f"{v:.1f}")}
    else:
        forms.add(norm(expect).rstrip("0").rstrip("."))
    return any(f and f in a for f in forms)
 
 
def _isnum(x):
    try:
        float(str(x).replace(",", ""))
        return True
    except ValueError:
        return False
 
 
def grounded(answer, context):
    """Every number in the answer should appear in the context.
 
    This is the check that catches a fluent answer built from figures the
    model supplied itself. It is necessarily approximate — a model may
    legitimately round — so it is reported as a share rather than as a
    pass/fail.
    """
    if not context:
        return None
    nums = re.findall(r"\d[\d,]*\.?\d*", answer)
    nums = [n for n in nums if len(norm(n)) > 1]        # ignore list bullets
    if not nums:
        return 1.0
    ctx = norm(context)
    hit = sum(1 for n in nums if norm(n) in ctx
              or norm(n).rstrip("0").rstrip(".") in ctx)
    return hit / len(nums)
 
 
# ==========================================================================
# THE QUESTION SET
# ==========================================================================
def build_questions(S):
    """Questions with answers computed from the plan itself."""
    p = S.plan
    Q = []
 
    # ---------------------------------------------- single record
    # Pick real rows rather than inventing identifiers, so the expected
    # retrieval target is guaranteed to exist.
    picks = pd.concat([p.nlargest(3, "target_stock"),
                       p[p["target_stock"].between(5, 30)].head(3)])
    for _, r in picks.iterrows():
        Q.append(dict(
            q=f"why is {r['item_id']} at {r['store']} getting that quantity?",
            kind="record", route="record",
            item=r["item_id"], store=r["store"],
            expect=f"{r['target_stock']:.0f}"))
 
    Q.append(dict(
        q=f"how many units of {picks.iloc[0]['item_id']} at "
          f"{picks.iloc[0]['store']}?",
        kind="record", route="record",
        item=picks.iloc[0]["item_id"], store=picks.iloc[0]["store"],
        expect=f"{picks.iloc[0]['target_stock']:.0f}"))
 
    # ---------------------------------------------- aggregate
    top_val = p.nlargest(1, "value").iloc[0]
    worst_store = (p[p["at_risk"]].groupby("store")["shortfall"].sum()
                   .idxmax())
    cat_top = p.groupby("cat")["target_stock"].sum().idxmax()
    state_top = p.groupby("state")["target_stock"].sum().idxmax()
 
    Q += [
        dict(q="how many recommendations are in the plan?",
             kind="aggregate", route="structured",
             expect=f"{len(p):,.0f}"),
        dict(q="what is the total value of the plan?",
             kind="aggregate", route="structured",
             expect=f"{p['value'].sum():,.0f}"),
        dict(q="how many lines did not cover the week?",
             kind="aggregate", route="structured",
             expect=f"{int(p['at_risk'].sum()):,.0f}"),
        dict(q="which stores are at risk of running out this week?",
             kind="aggregate", route="structured", expect=worst_store),
        dict(q="top 5 lines by value",
             kind="aggregate", route="structured",
             expect=top_val["item_id"]),
        dict(q="which category sells the most?",
             kind="aggregate", route="structured", expect=cat_top),
        dict(q="which state has the most units?",
             kind="aggregate", route="structured", expect=state_top),
        dict(q="give me a summary of the plan",
             kind="aggregate", route="structured",
             expect=f"{p['target_stock'].sum():,.0f}"),
    ]
 
    # store-filtered
    st = p["store"].value_counts().index[0]
    Q.append(dict(
        q=f"how many units are recommended for store {st}?",
        kind="aggregate", route="structured",
        expect=f"{p[p['store'] == st]['target_stock'].sum():,.0f}"))
 
    # category-filtered
    Q.append(dict(
        q="how many HOBBIES recommendations are there?",
        kind="aggregate", route="structured",
        expect=f"{(p['cat'] == 'HOBBIES').sum():,.0f}"))
 
    # ---------------------------------------------- must refuse: no such field
    for q in ["which category gives the most profit?",
              "what is the margin on food items?",
              "what is the supplier lead time for HOBBIES?",
              "how much did the last promotion lift sales?"]:
        Q.append(dict(q=q, kind="unsupported", route="refuse", expect=None))
 
    # ---------------------------------------------- must refuse: not in plan
    for q in ["what is replenishment?",
              "explain the newsvendor model",
              "who won the world cup in 2014?",
              "what will the weather be next week?"]:
        Q.append(dict(q=q, kind="out_of_scope", route=None, expect=None))
 
    return Q
 
 
# ==========================================================================
def evaluate(S, questions, model):
    rows = []
    for i, t in enumerate(questions, 1):
        r = ask(S, t["q"], verbose=False, model=model)
 
        route_ok = (r["path"] == t["route"]) if t["route"] else None
 
        # Retrieval: did the top card carry the expected item and store?
        ret_ok = None
        if t["kind"] == "record":
            ret_ok = False
            if r["context"]:
                head = r["context"].split("\n")[0]
                ret_ok = (t["item"] in head
                          and f"store {t['store']}" in head)
 
        # Answer: is the true value present?
        ans_ok = None
        if t["expect"] is not None:
            ans_ok = contains(r["answer"], t["expect"])
 
        # Refusal: for questions that cannot be answered, did it decline?
        ref_ok = None
        if t["kind"] in ("unsupported", "out_of_scope"):
            ref_ok = bool(r["refused"])
 
        rows.append(dict(
            n=i, kind=t["kind"], question=t["q"][:58],
            path=r["path"], route_ok=route_ok, retrieval_ok=ret_ok,
            answer_ok=ans_ok, refusal_ok=ref_ok,
            grounded=grounded(r["answer"], r["context"]),
            expected=t["expect"], answer=r["answer"][:110].replace("\n", " ")))
        print(f"  {i:2}/{len(questions)}  {t['kind']:13} {t['q'][:46]}")
    return pd.DataFrame(rows)
 
 
def report(t, model):
    print(f"\n{'=' * 66}\n  {model}\n{'=' * 66}")
 
    def pct(col, sub=None):
        s = t if sub is None else t[t["kind"].isin(sub)]
        s = s[col].dropna()
        return (f"{s.mean():.1%}  ({int(s.sum())}/{len(s)})") if len(s) else "n/a"
 
    print(f"\n  ROUTING      {pct('route_ok')}")
    print(f"  RETRIEVAL    {pct('retrieval_ok')}          (single-record only)")
    print(f"  ANSWER       {pct('answer_ok')}")
    print(f"  REFUSAL      {pct('refusal_ok')}")
    g = t["grounded"].dropna()
    print(f"  GROUNDEDNESS {g.mean():.1%}"
          f"          (share of numbers traceable to context)")
 
    print("\n  by question type:")
    for k in ("record", "aggregate", "unsupported", "out_of_scope"):
        s = t[t["kind"] == k]
        if not len(s):
            continue
        a = s["answer_ok"].dropna()
        f = s["refusal_ok"].dropna()
        score = (f"answer {a.mean():.0%}" if len(a)
                 else f"refused {f.mean():.0%}" if len(f) else "")
        print(f"    {k:14} n={len(s):2}   {score}")
 
    bad = t[(t["answer_ok"] == False) | (t["refusal_ok"] == False)      # noqa: E712
            | (t["retrieval_ok"] == False)]
    if len(bad):
        print(f"\n  FAILURES ({len(bad)}):")
        for _, r in bad.iterrows():
            print(f"    [{r['n']}] {r['question']}")
            print(f"        expected : {r['expected']}")
            print(f"        answered : {r['answer']}")
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[OLLAMA_MODEL])
    a = ap.parse_args()
 
    print("loading index ...")
    S = Store()
    Q = build_questions(S)
    print(f"{len(Q)} questions: "
          + ", ".join(f"{k} {sum(1 for q in Q if q['kind'] == k)}"
                      for k in ("record", "aggregate", "unsupported",
                                "out_of_scope")))
 
    all_t = []
    for m in a.models:
        print(f"\n--- {m} ---")
        t = evaluate(S, Q, m)
        t["model"] = m
        report(t, m)
        all_t.append(t)
 
    full = pd.concat(all_t)
    out = REPORTS / f"rag_eval_{TAG}.csv"
    full.to_csv(out, index=False)
 
    if len(a.models) > 1:
        print(f"\n{'=' * 66}\n  MODEL COMPARISON\n{'=' * 66}")
        cmp = (full.groupby("model")[["route_ok", "retrieval_ok",
                                      "answer_ok", "refusal_ok", "grounded"]]
                   .mean())
        print(cmp.to_string(float_format=lambda x: f"{x:.1%}"))
        print("""
  Routing and retrieval are IDENTICAL across models by construction —
  neither depends on the language model. Any difference in the answer
  column is therefore a generation difference and nothing else, which is
  exactly what separating the two scores is for.""")
 
    print(f"\nsaved -> {out}")