"""Stage 5 — the retrieval assistant.
 
A planner who cannot interrogate a recommendation will override it. This
file lets them ask.
 
THE DESIGN DECISION THAT MATTERS IS THE ROUTER, not the retrieval.
 
  "Why is this store getting 308 units?"      -> ONE record. Retrieval.
  "Which stores run out this week?"           -> A FILTER over the whole
                                                 plan. Retrieval is
                                                 structurally bad at this.
 
Similarity search returns the k most similar records. If forty stores are
at risk and k is five, it returns five — and it has no way to know it
missed thirty-five, because "most similar" and "all matching" are different
questions. Asking an embedding model to count is asking it to do arithmetic
by resemblance.
 
So questions are routed: single-record questions go to the vector index,
aggregate questions go to a pandas filter over the full plan, and the
language model only ever phrases what was retrieved. It never computes.
 
Everything is local. No inventory data leaves the machine.
 
    python src/rag.py --build          build the corpus and index
    python src/rag.py --ask "..."      one question
    python src/rag.py                  interactive
"""
 
import argparse
import json
import re
import sys
import numpy as np
import pandas as pd
import requests
from config import PROCESSED, REPORTS, SCOPE, SAFE_SHIFT
 
TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"
INDEX_DIR = PROCESSED / "rag"
INDEX_DIR.mkdir(parents=True, exist_ok=True)
 
# Embeddings come from Ollama, not sentence-transformers.
#
# torch cannot load on this machine: Application Control blocks its DLLs,
# so the package installs but fails at import. Ollama is a signed
# standalone binary and is unaffected, and it serves embedding models over
# the same HTTP API already used for generation.
#
# Worth recording in the write-up. A managed machine may permit a signed
# application while blocking a Python package that ships its own native
# libraries — which is a reproducibility constraint a reader may also hit.
OLLAMA_HOST = "http://localhost:11434"
GEN_URL = f"{OLLAMA_HOST}/api/generate"
EMB_URL = f"{OLLAMA_HOST}/api/embed"
EMBED_MODEL = "nomic-embed-text"
OLLAMA_MODEL = "llama3.2:3b"
TOP_K = 5
 
# A store is "at risk" if the recommendation does not cover the week it has
# to last. Stated once here so the assistant and the plan agree.
RISK_COVER = 1.0
 
 
# ==========================================================================
# 1. THE CORPUS
# ==========================================================================
def build_corpus():
    """One card per recommendation, plus a small set of summary cards.
 
    Cards are written as sentences rather than as field dumps, because the
    embedding model was trained on prose. "HOBBIES_1_234|CA_3|308" and
    "recommend 308 units of HOBBIES_1_234 for store CA_3" retrieve very
    differently for the same question.
    """
    src = REPORTS / f"explanations_{TAG}.csv"
    if not src.exists():
        sys.exit(f"no explanations file at {src}. Run explain.py first.")
 
    plan = pd.read_csv(src)
    print(f"loaded {len(plan):,} recommendations")
 
    plan["store"] = plan["store_key"].str.split("::").str[-1]
    plan["state"] = plan["store_key"].str.split("::").str[0]
    plan["value"] = plan["target_stock"] * plan["price"]
    plan["cat"] = plan["item_id"].str.split("_").str[0]
 
    # Risk flag: does the recommendation cover the week it must last?
    # y7 is what actually sold, so this is measurable after the fact.
    plan["shortfall"] = np.maximum(plan["y7"] - plan["target_stock"], 0)
    plan["at_risk"] = plan["shortfall"] > 0
 
    cards, meta = [], []
    for i, r in plan.iterrows():
        cards.append(
            f"Recommendation for item {r['item_id']} at store {r['store']} "
            f"in {r['state']}, decision day {r['d']}. "
            f"Recommended stock {r['target_stock']:.0f} units at "
            f"${r['price']:.2f} each, value ${r['value']:.2f}. "
            f"Category {r['cat']}. "
            f"Reason: {r['explanation']}"
        )
        meta.append(dict(kind="recommendation", item=r["item_id"],
                         store=r["store"], state=r["state"], day=int(r["d"]),
                         qty=float(r["target_stock"]), price=float(r["price"]),
                         value=float(r["value"]), actual=float(r["y7"]),
                         at_risk=bool(r["at_risk"]), row=int(i)))
 
    # ---- summary cards: store, category, and the plan as a whole
    for store, g in plan.groupby("store"):
        cards.append(
            f"Store {store} summary. {len(g):,} recommendations totalling "
            f"{g['target_stock'].sum():,.0f} units, value "
            f"${g['value'].sum():,.0f}. "
            f"{int(g['at_risk'].sum())} lines did not cover the week's demand."
        )
        meta.append(dict(kind="store_summary", store=store))
 
    for cat, g in plan.groupby("cat"):
        cards.append(
            f"Category {cat} summary. {len(g):,} recommendations totalling "
            f"{g['target_stock'].sum():,.0f} units, value "
            f"${g['value'].sum():,.0f}, average recommendation "
            f"{g['target_stock'].mean():.1f} units."
        )
        meta.append(dict(kind="category_summary", cat=cat))
 
    cards.append(
        f"Plan summary. {len(plan):,} recommendations across "
        f"{plan['item_id'].nunique():,} items and {plan['store'].nunique()} "
        f"stores, total {plan['target_stock'].sum():,.0f} units, "
        f"value ${plan['value'].sum():,.0f}."
    )
    meta.append(dict(kind="plan_summary"))
 
    print(f"corpus: {len(cards):,} cards "
          f"({len(plan):,} records + {len(cards) - len(plan)} summaries)")
    return plan, cards, meta
 
 
def embed(texts, batch=96):
    """Embed a list of strings via Ollama's HTTP API.

    Batched: one request per 96 cards rather than one per card, which is
    the difference between two minutes and half an hour on 30,000 cards.
    """
    out = []
    for a in range(0, len(texts), batch):
        chunk = texts[a:a + batch]
        r = requests.post(EMB_URL, timeout=300,
                          json=dict(model=EMBED_MODEL, input=chunk))
        r.raise_for_status()
        out.extend(r.json()["embeddings"])
        done = min(a + batch, len(texts))
        print(f"\r  embedded {done:,} / {len(texts):,}", end="", flush=True)
    print()
    v = np.asarray(out, dtype="float32")
    # Normalise once, here. Then cosine similarity is a plain dot product
    # at query time — no division, no loop, no vector database.
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def build_index():
    plan, cards, meta = build_corpus()
    try:
        requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5).raise_for_status()
    except Exception:                                    # noqa: BLE001
        sys.exit("Ollama is not reachable. Start it, then "
                 f"`ollama pull {EMBED_MODEL}`.")

    print(f"embedding {len(cards):,} cards with {EMBED_MODEL} ...")
    emb = embed(cards)

    np.save(INDEX_DIR / f"emb_{TAG}.npy", emb)
    with open(INDEX_DIR / f"cards_{TAG}.json", "w", encoding="utf-8") as f:
        json.dump({"cards": cards, "meta": meta}, f)
    plan.to_parquet(INDEX_DIR / f"plan_{TAG}.parquet", index=False)

    print(f"index: {emb.shape[0]:,} x {emb.shape[1]}  "
          f"({emb.nbytes / 1e6:.0f} MB)")
    print(f"saved -> {INDEX_DIR}")  
 
class Store:
    """Loads once, answers many."""
 
    def __init__(self):
        self.emb = np.load(INDEX_DIR / f"emb_{TAG}.npy")
        blob = json.load(open(INDEX_DIR / f"cards_{TAG}.json", encoding="utf-8"))
        self.cards, self.meta = blob["cards"], blob["meta"]
        self.plan = pd.read_parquet(INDEX_DIR / f"plan_{TAG}.parquet")

    def search(self, q, k=TOP_K, prefilter=None):
        """Cosine similarity. Embeddings are normalised, so a dot product
        IS the cosine. Thirty thousand cards is a single matrix multiply."""
        v = embed([q])[0]
        sims = self.emb @ v
        if prefilter is not None:
            mask = np.full(len(sims), -np.inf)
            mask[prefilter] = 0.0
            sims = sims + mask
        idx = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(int(i), float(sims[i])) for i in idx if np.isfinite(sims[i])]
 
 
# ==========================================================================
# 2. THE ROUTER
# ==========================================================================
ITEM_RE = re.compile(r"\b(FOODS|HOBBIES|HOUSEHOLD)_\d+_\d+\b", re.I)
STORE_RE = re.compile(r"\b(CA|TX|WI)_\d\b", re.I)
 
AGGREGATE = ["which", "how many", "how much", "list", "all ", "every",
             "top ", "most", "least", "highest", "lowest", "total",
             "average", "count", "rank", "worst", "best", "risk",
             "run out", "stock out", "stockout", "summary", "across"]
 
 
# Fields the plan does NOT contain. A question about any of these cannot
# be answered from the corpus, and the honest response is to say so rather
# than retrieve the nearest cards and let the model improvise.
UNSUPPORTED = ["profit", "margin", "cost price", "supplier", "lead time",
               "competitor", "weather", "promotion", "discount",
               "forecast accuracy", "mase", "wrmsse"]

GROUPABLE = ["category", "categories", "state", "region", "store"]


def route(q):
    """Decide how a question should be answered.

    Deliberately simple and inspectable. The point of this stage is that a
    planner can see why they got the answer they got.
    """
    ql = q.lower()
    item = ITEM_RE.search(q)
    store = STORE_RE.search(q)

    if any(w in ql for w in UNSUPPORTED):
        return "refuse", dict(reason="asks about a field the plan does not hold")

    # A named item is a single-record question even if it contains an
    # aggregate word: "how much of HOBBIES_1_234" is still one record.
    if item:
        return "record", dict(item=item.group(0).upper(),
                              store=store.group(0).upper() if store else None)

    group = next((g for g in GROUPABLE if g in ql), None)
    if any(w in ql for w in AGGREGATE) or group:
        return "structured", dict(
            store=store.group(0).upper() if store else None, group=group)

    return "record", dict(item=None, store=None)
 
 
# ==========================================================================
# 3. THE STRUCTURED PATH — pandas, never the model
# ==========================================================================
def answer_structured(store_obj, q, ent):
    """Aggregate questions are answered by FILTERING THE WHOLE PLAN.
 
    Nothing here is approximate. If forty stores are at risk, forty are
    reported — which similarity search cannot guarantee at any k."""
    p = store_obj.plan
    ql = q.lower()
    if ent.get("store"):
        p = p[p["store"] == ent["store"]]
 
    for cat in ("FOODS", "HOBBIES", "HOUSEHOLD"):
        if cat.lower() in ql:
            p = p[p["cat"] == cat]
    # --- grouped aggregation. "Which category sells the most" is a
    # GROUPED question, not a top-N-rows question. Without this branch the
    # "most" keyword falls through to the row-level top-10 and the model
    # answers with an item where a category was asked for.
    if ent.get("group"):
        col = {"category": "cat", "categories": "cat", "state": "state",
               "region": "state", "store": "store"}[ent["group"]]
        g = (p.groupby(col)
               .agg(lines=("item_id", "size"),
                    units=("target_stock", "sum"),
                    value=("value", "sum"),
                    lines_short=("at_risk", "sum"))
               .sort_values("units", ascending=False))
        return (f"Totals by {ent['group']}:\n"
                + g.to_string(float_format=lambda x: f"{x:,.0f}")), None
    
    
    if p.empty:
        return None, "no rows match that filter"
 
    # --- at risk / running out
    if any(w in ql for w in ("risk", "run out", "stock out", "stockout",
                             "short")):
        r = p[p["at_risk"]]
        by = (r.groupby("store")
                .agg(lines=("item_id", "size"),
                     units_short=("shortfall", "sum"))
                .sort_values("units_short", ascending=False))
        facts = (f"{len(r):,} of {len(p):,} recommendations did not cover "
                 f"the week's demand.\nBy store:\n"
                 + by.to_string(float_format=lambda x: f"{x:,.0f}"))
        return facts, None
 
    # --- top / largest by value or quantity
    if any(w in ql for w in ("top", "highest", "largest", "biggest", "most")):
        col = "target_stock" if "unit" in ql or "quantit" in ql else "value"
        n = 10
        m = re.search(r"top\s+(\d+)", ql)
        if m:
            n = int(m.group(1))
        t = p.nlargest(n, col)[["item_id", "store", "d", "target_stock",
                                "price", "value"]]
        return (f"Top {n} by {col}:\n"
                + t.to_string(index=False,
                              float_format=lambda x: f"{x:,.2f}")), None
 
    if any(w in ql for w in ("lowest", "smallest", "least")):
        t = p.nsmallest(10, "value")[["item_id", "store", "d",
                                      "target_stock", "value"]]
        return ("Lowest 10 by value:\n"
                + t.to_string(index=False,
                              float_format=lambda x: f"{x:,.2f}")), None
 
    # --- counts and totals
    facts = (
        f"{len(p):,} recommendations.\n"
        f"Total units {p['target_stock'].sum():,.0f}, "
        f"value ${p['value'].sum():,.0f}.\n"
        f"Average recommendation {p['target_stock'].mean():.1f} units.\n"
        f"{int(p['at_risk'].sum()):,} lines did not cover the week.\n"
        f"By store:\n"
        + p.groupby("store")["target_stock"].sum()
           .sort_values(ascending=False)
           .to_string(float_format=lambda x: f"{x:,.0f}")
    )
    return facts, None
 
 
# ==========================================================================
# 4. THE RETRIEVAL PATH
# ==========================================================================
def answer_record(store_obj, q, ent):
    """Single-record questions.
 
    When the question names an item, the index is PRE-FILTERED to that
    item's cards before similarity is applied. Embeddings are poor at exact
    identifier matching — HOBBIES_1_234 and HOBBIES_1_235 are nearly
    identical vectors — so leaving it to similarity alone retrieves the
    wrong product a meaningful share of the time.
    """
    pre = None
    if ent.get("item"):
        hits = [i for i, m in enumerate(store_obj.meta)
                if m.get("item") == ent["item"]
                and (ent["store"] is None or m.get("store") == ent["store"])]
        if hits:
            pre = np.array(hits)
        else:
            return None, f"no recommendation found for {ent['item']}"
 
    got = store_obj.search(q, prefilter=pre)
    if not got:
        return None, "nothing retrieved"

    # A general-knowledge question ("what is replenishment?") is dissimilar
    # from every card, but similarity search always returns SOMETHING. The
    # floor is what turns "here are the five least-bad matches" into "the
    # plan does not answer this".
    if pre is None and got[0][1] < 0.55:
        return None, f"nothing in the plan is relevant (best match {got[0][1]:.2f})"

    return "\n\n".join(f"[{n+1}] {store_obj.cards[i]}"
                       for n, (i, _) in enumerate(got)), None
 
 
# ==========================================================================
# 5. GENERATION — grounded, cited, and allowed to refuse
# ==========================================================================
SYSTEM = """You are a replenishment planning assistant. Answer ONLY from \
the CONTEXT below.
 
Rules, without exception:
- Use only facts that appear in the CONTEXT. Never add figures of your own.
- Never calculate. Every number you need is already in the CONTEXT.
- Cite the record you used, e.g. [1], or say "from the plan summary".
- If the CONTEXT does not answer the question, say exactly:
  "The plan does not contain that information."
- Be brief. Two or three sentences.
"""
 
 
def generate(q, context, model=OLLAMA_MODEL):
    prompt = f"{SYSTEM}\nCONTEXT:\n{context}\n\nQUESTION: {q}\n\nANSWER:"
    try:
        r = requests.post(GEN_URL, timeout=120, json=dict(
            model=model, prompt=prompt, stream=False,
            options=dict(temperature=0.0, num_predict=600)))
        r.raise_for_status()
        return r.json()["response"].strip()
    except requests.exceptions.ConnectionError:
        return ("[Ollama is not running. Start it with `ollama serve`, or "
                "read the retrieved records above.]")
    except Exception as e:                          # noqa: BLE001
        return f"[generation failed: {e}]"
 
 
def ask(store_obj, q, verbose=True, model=OLLAMA_MODEL):
    path, ent = route(q)
    if path == "refuse":
        if verbose:
            print(f"\n  route   : refuse")
            print(f"  reason  : {ent['reason']}")
            print(f"\n  answer  : The plan does not contain that "
                  f"information.\n")
        return dict(question=q, path=path, entity=ent, context=None,
                    answer="The plan does not contain that information.",
                    refused=True, note=ent["reason"])
    handler = answer_structured if path == "structured" else answer_record
    context, err = handler(store_obj, q, ent)
 
    if err or context is None:
        if verbose:
            print(f"\n  route   : {path} -> refused")
            print(f"  reason  : {err}")
            print(f"\n  answer  : The plan does not contain that "
                  f"information.\n")
        return dict(question=q, path=path, entity=ent, context=None,
                    answer="The plan does not contain that information.",
                    refused=True, note=err)
 
    ans = generate(q, context, model)
    if verbose:
        print(f"\n  route   : {path}"
              + (f"  ({ent['item']})" if ent.get("item") else ""))
        print(f"  context :\n    " + context.replace("\n", "\n    ")[:900])
        print(f"\n  answer  : {ans}\n")
    return dict(question=q, path=path, entity=ent, context=context,
                answer=ans, refused=False, note=None)
 
 
# ==========================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="build corpus and index")
    ap.add_argument("--ask", type=str, help="a single question")
    ap.add_argument("--model", default=OLLAMA_MODEL)
    a = ap.parse_args()
 
    if a.build:
        build_index()
        sys.exit(0)
 
    if not (INDEX_DIR / f"emb_{TAG}.npy").exists():
        sys.exit("no index. Run: python src/rag.py --build")
 
    print("loading index ...")
    S = Store()
    print(f"ready: {len(S.cards):,} cards, model {a.model}\n")
 
    if a.ask:
        ask(S, a.ask, model=a.model)
        sys.exit(0)
 
    print("Ask a question, or 'quit'. Try:")
    print("  why is HOBBIES_1_234 at CA_3 getting that quantity?")
    print("  which stores are at risk of running out this week?")
    print("  top 10 lines by value")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("quit", "exit", "q", ""):
            break
        ask(S, q, model=a.model)