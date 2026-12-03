"""Query expansion: hand-written synonym rules vs. letting a language model write the alternative searches.

    python eval/expansion_eval.py --llm ollama:qwen2.5:7b
    OBSERVER_ALLOW_REMOTE_LLM=1 python eval/expansion_eval.py --llm claude:haiku

Variants, all on the same keyword search with context reranking:
    none        the question as typed (agent_sparse)
    rules       + the hand-written synonym groups (observer_sparse; the Milestone 3 approach)
    llm         the model writes up to 5 searches (abbreviations, synonyms, brand/generic and lay terms); each is run
                and the results are fused (reciprocal rank fusion), without the synonym rules
    llm+rules   the same, with the synonym rules also on
This isolates the query-expansion step that the tool agent performs during a chat (it decides its own searches).
Writes results/<timestamp>_expansion.md, including the searches the model wrote for each question.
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
from core.llm import extract_json  # noqa: E402
from core.retrieval import SYSTEMS, Searcher, multi_query_search  # noqa: E402
from metrics import aggregate, score_example  # noqa: E402

PROMPT = """You write search queries for a keyword search over clinic visit notes.
Question: {q}
Write up to 5 short search queries that together find every visit answering the question: the key concept, its
abbreviations, synonyms, generic and brand drug names, drug classes and lay terms. Keep words like "denied" or
"family history" when the question is about them. Reply with JSON only: {{"queries": ["...", "..."]}}"""


def llm_queries(model, question):
    msg = model.invoke([{"role": "user", "content": PROMPT.format(q=question)}])
    text = msg.content if isinstance(msg.content, str) else "".join(b.get("text", "") for b in msg.content if isinstance(b, dict))
    try:
        qs = extract_json(text).get("queries", [])
    except (ValueError, TypeError, AttributeError):
        qs = []
    return [question] + [q for q in qs if isinstance(q, str)][:5]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--llm", default=os.getenv("OBSERVER_LLM", "ollama:qwen2.5:7b"))
    p.add_argument("--split", default="dev", choices=["train", "dev", "test", "all"])
    p.add_argument("--per-category", type=int, help="at most N questions per category, spread over topics and wordings (category query set)")
    a = p.parse_args()
    visits = load_visits()
    examples = [e for e in load_jsonl() if e["expected_output"] and (a.split == "all" or e["split"] == a.split)]
    examples = per_category(examples, a.per_category)
    plain, rules = Searcher(visits, SYSTEMS["agent_sparse"]), Searcher(visits, SYSTEMS["observer_sparse"])
    runs = {"none": [plain(e["input"]) for e in examples], "rules": [rules(e["input"]) for e in examples]}
    written = {}
    try:
        from core.lc_agent import make_chat_model
        model, name, local, _ = make_chat_model(a.llm)
        if not local and os.getenv("OBSERVER_ALLOW_REMOTE_LLM") != "1":
            raise RuntimeError(f"{name} is remote: set OBSERVER_ALLOW_REMOTE_LLM=1 (approved use only)")
        written = {e["id"]: llm_queries(model, e["input"]) for e in examples}
        runs["llm"] = [[r["doc_id"] for r in multi_query_search(plain, written[e["id"]], k=20)] for e in examples]
        runs["llm+rules"] = [[r["doc_id"] for r in multi_query_search(rules, written[e["id"]], k=20)] for e in examples]
    except Exception as e:  # noqa: BLE001 - no model here: report the rule variants only
        print(f"LLM variants skipped: {type(e).__name__}: {str(e)[:150]}")
    lines = [f"# Query expansion ({a.split}, {len(examples)} queries), {datetime.now():%Y-%m-%d %H:%M}\n",
             f"Model for llm variants: {a.llm if written else 'not available'}; data {fingerprint()}.\n",
             "| Variant | nDCG@10 | Recall@10 | MRR |", "|---|---|---|---|"]
    by_cat = {}
    for name, ranked in runs.items():
        sc = [score_example(r, e["expected_output"]) for r, e in zip(ranked, examples)]
        m = aggregate(sc)
        lines.append(f"| {name} | {m['nDCG@10']:.3f} | {m['Recall@10']:.3f} | {m['MRR']:.3f} |")
        for e, s in zip(examples, sc):
            by_cat.setdefault(e["category"], {}).setdefault(name, []).append(s)
        print(f"  {name:<10} nDCG@10 {m['nDCG@10']:.3f}")
    lines += ["\n| Category | " + " | ".join(runs) + " |", "|---" * (len(runs) + 1) + "|"]
    for cat, d in sorted(by_cat.items()):
        lines.append(f"| {cat} | " + " | ".join(f"{aggregate(d[n])['nDCG@10']:.2f}" for n in runs) + " |")
    if written:
        lines += ["\n## Searches the model wrote\n", "| Question | Searches |", "|---|---|"]
        lines += [f"| {e['input']} | {' · '.join(written[e['id']][1:])} |" for e in examples]
    out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_expansion.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
