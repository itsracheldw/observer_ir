"""How much visit text should the tool agent see? Snippets vs longer passages vs whole visits.

    python eval/context_eval.py --llm ollama:qwen2.5:7b
    python eval/context_eval.py --llm ollama:qwen2.5:7b --variants snippet full   # pick variants
    python eval/context_eval.py --llm ollama:qwen2.5:7b --split test              # once, at milestones
    python eval/context_eval.py --llm ollama:qwen2.5:3b --variants snippet full --limit 10   # CPU-only laptop

Variants (settings from core/lc_agent.py DEFAULT_CONTEXT):
    short         200-character passage per search result; get_visit available
    snippet       600-character passage; get_visit available (the current default)
    snippet_only  600-character passage; no get_visit (the model never sees more than the passage)
    full          the first 400 words of every result's note (plus medications) in each search result; no get_visit;
                  16k-token context window so the results fit
Every labeled question goes to the agent as a first message. For each variant the report gives:
    citation precision  share of the visits cited in the answer that are labeled relevant
    citation recall     relevant visits cited / min(relevant visits, 8) (the answer lists at most 8 visits)
    nDCG@10             of the visits the agent's searches returned, in order
    abstained, fallbacks, visits opened, tokens per turn, turn p50 latency
More text costs tokens and time; the question is whether it buys more correct citations.
Writes results/<timestamp>_context.md with metrics only (no question-level visit IDs, no note text).
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from core.data import fingerprint, load_jsonl, load_visits, per_category  # noqa: E402
from core.retrieval import SYSTEMS, Searcher  # noqa: E402
from metrics import ndcg_at_k  # noqa: E402

VARIANTS = {
    "short": {"passage_chars": 200},
    "snippet": {},
    "snippet_only": {"open": False},
    "full": {"full_words": 400, "open": False, "tokens": 14000, "num_ctx": 16384},
}


def citation_scores(cited, expected):
    """(precision, recall) of the cited visits against binary labels. Precision is None when nothing was cited."""
    relevant = {d for d, g in expected.items() if g == 1}
    hits = len(set(cited) & relevant)
    precision = hits / len(set(cited)) if cited else None
    recall = hits / min(len(relevant), 8) if relevant else 0.0
    return precision, recall


def run_variant(agent, examples):
    """One first-turn chat per question. Returns the per-variant summary dict."""
    prec, rec, ndcg, lat, toks = [], [], [], [], []
    abstained = fallbacks = opened = 0
    for i, e in enumerate(examples, 1):
        out = agent.turn(agent.new_session(), e["input"])
        print(f"   {i}/{len(examples)} {e['id']}  {out['timings']['total_ms'] / 1000:.1f} s"
              + ("  (fallback)" if out["fallback"] else ""), flush=True)
        p, r = citation_scores(out["checks"]["citations"], e["expected_output"])
        if p is not None:
            prec.append(p)
        rec.append(r)
        ndcg.append(ndcg_at_k(out["ranked_ids"], e["expected_output"], 10))
        lat.append(out["timings"]["total_ms"])
        toks.append(out["tokens"]["input"] + out["tokens"]["output"])
        abstained += bool(out["checks"]["abstained"])
        fallbacks += bool(out["fallback"])
        opened += out.get("counts", {}).get("opened", 0)
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    return {"precision": mean(prec), "recall": mean(rec), "ndcg": mean(ndcg), "p50": sorted(lat)[len(lat) // 2],
            "tokens": mean(toks), "abstained": abstained, "fallbacks": fallbacks, "opened": opened / len(examples)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--llm", default=os.getenv("OBSERVER_LLM", "ollama:qwen2.5:7b"))
    p.add_argument("--system", default="observer_ltr", choices=list(SYSTEMS))
    p.add_argument("--split", default="dev", choices=["train", "dev", "test", "all"])
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument("--limit", type=int, help="only the first N labeled questions")
    p.add_argument("--per-category", type=int, help="at most N questions per category, spread over topics and wordings (category query set)")
    a = p.parse_args()

    from core.lc_agent import ToolAgent, make_agent
    visits = load_visits()
    vmap = {v["doc_id"]: v for v in visits}
    searcher = Searcher(visits, SYSTEMS[a.system])
    examples = [e for e in load_jsonl() if e["expected_output"] and (a.split == "all" or e["split"] == a.split)]
    examples = per_category(examples, a.per_category)[:a.limit]
    lines = [f"# Agent context: snippets vs full visits ({a.split}, {len(examples)} queries), {datetime.now():%Y-%m-%d %H:%M}\n",
             f"Model {a.llm}; retrieval {a.system}; {len(visits)} live visits; data {fingerprint()}.\n",
             "| Variant | Citation precision | Citation recall | nDCG@10 | Abstained | Fallbacks | Opened / turn | "
             "Tokens / turn | Turn p50 (ms) |", "|---|---|---|---|---|---|---|---|---|"]
    ran = 0
    for name in a.variants:
        agent = make_agent(searcher, vmap, a.llm, context=VARIANTS[name])
        if not isinstance(agent, ToolAgent) or not agent.use_model:
            status = getattr(agent, "llm_status", "no tool calling or not reachable")
            print(f"{name}: skipped, {a.llm} can't drive the tool agent here ({status})")
            continue
        print(f"== {name} {VARIANTS[name] or '(default)'}")
        m = run_variant(agent, examples)
        ran += 1
        print(f"   citation precision {m['precision']:.3f}  recall {m['recall']:.3f}  nDCG@10 {m['ndcg']:.3f}  "
              f"tokens/turn {m['tokens']:.0f}  p50 {m['p50']:.0f} ms")
        lines.append(f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | {m['ndcg']:.3f} | {m['abstained']}/{len(examples)} | "
                     f"{m['fallbacks']}/{len(examples)} | {m['opened']:.2f} | {m['tokens']:.0f} | {m['p50']:.0f} |")
    if not ran:
        print("No variant ran: start Ollama (ollama serve) and pull a model with tool calling, e.g. qwen2.5:7b.")
        return
    lines += ["", "Settings: " + "; ".join(f"`{n}` {VARIANTS[n] or 'default'}" for n in a.variants) + ".",
              f"With {len(examples)} questions, differences under about 0.05 are within noise."]
    out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_context.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
