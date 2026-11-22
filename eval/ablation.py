"""Ablations: change one design choice at a time and compare on the live-data dev queries.

    python eval/ablation.py              # every ablation (MiniLM ones are skipped if the model can't load)
    python eval/ablation.py --only A1 A2

Each ablation compares two configs that differ in exactly one setting. Results go to the screen and to
results/<timestamp>_ablations.md.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.data import load_jsonl, load_visits  # noqa: E402
from core.retrieval import BASE  # noqa: E402
from harness import evaluate  # noqa: E402

SPARSE = {**BASE, "methods": ["bm25"]}
ABLATIONS = {
    "A1": ("Context reranking (negation / family / history)",
           {**SPARSE, "expand": True}, {**SPARSE, "expand": True, "rerank": True}),
    "A2": ("Clinical query expansion (synonyms and abbreviations)",
           {**SPARSE, "rerank": True}, {**SPARSE, "rerank": True, "expand": True}),
    "A3": ("Chunk size for BM25: 512 vs 200 words",
           {**SPARSE, "chunk_words": 512}, {**SPARSE, "chunk_words": 200}),
    "A4": ("Fusing TF-IDF with BM25 (both with expansion + rerank)",
           {**SPARSE, "expand": True, "rerank": True}, {**SPARSE, "methods": ["bm25", "tfidf"], "expand": True, "rerank": True}),
    "A5": ("Chunk size for MiniLM: 512 vs 180 words (model reads ~256 tokens)",
           {**BASE, "methods": ["minilm"], "dense_chunk_words": 512}, {**BASE, "methods": ["minilm"], "dense_chunk_words": 180}),
    "A6": ("Dense vs sparse partner in the full system: BM25+TF-IDF vs BM25+MiniLM",
           {**SPARSE, "methods": ["bm25", "tfidf"], "expand": True, "rerank": True},
           {**BASE, "methods": ["bm25", "minilm"], "dense_chunk_words": 180, "expand": True, "rerank": True}),
    "A7": ("Embedding model in the full system: MiniLM vs bge-small",
           {**BASE, "methods": ["bm25", "minilm"], "dense_chunk_words": 180, "expand": True, "rerank": True},
           {**BASE, "methods": ["bm25", "bge"], "dense_chunk_words": 180, "expand": True, "rerank": True}),
    "A8": ("Cross-encoder reranker on the sparse system (before context reranking)",
           {**BASE, "methods": ["bm25", "tfidf"], "expand": True, "rerank": True},
           {**BASE, "methods": ["bm25", "tfidf"], "expand": True, "rerank": True, "cross_encoder": "msmarco"}),
}
METRICS = ["nDCG@10", "Recall@10", "MRR"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=list(ABLATIONS))
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test", "all"])
    args = parser.parse_args()

    visits, golden = load_visits(), load_jsonl()
    lines = [f"# Ablations ({args.split} queries), {datetime.now():%Y-%m-%d %H:%M}\n",
             "| ID | Change | Source | Metric | Without (A) | With (B) | Change |", "|---|---|---|---|---|---|---|"]
    cat_lines = ["\n## nDCG@10 by category (A -> B)\n"]
    for aid in args.only or ABLATIONS:
        title, a, b = ABLATIONS[aid]
        print(f"\n{aid}: {title}")
        for source in ("real",):
            corpus = [v for v in visits if v["source"] == source]
            examples = [e for e in golden if e["source"] == source and e["expected_output"]
                        and (args.split == "all" or e["split"] == args.split)]
            overall, by_cat, _ = evaluate({"A": a, "B": b}, corpus, examples, verbose=False)
            if len(overall) < 2:
                print(f"  {source:<9} skipped (a local model could not be loaded)")
                lines.append(f"| {aid} | {title} | {source} | - | skipped | skipped | local model unavailable (run with internet once) |")
                continue
            for m in METRICS:
                d = overall["B"][m] - overall["A"][m]
                lines.append(f"| {aid} | {title} | {source} | {m} | {overall['A'][m]:.3f} | {overall['B'][m]:.3f} | {d:+.3f} |")
            d = overall["B"]["nDCG@10"] - overall["A"]["nDCG@10"]
            print(f"  {source:<9} nDCG@10 {overall['A']['nDCG@10']:.3f} -> {overall['B']['nDCG@10']:.3f} ({d:+.3f})   "
                  f"Recall@10 {overall['A']['Recall@10']:.3f} -> {overall['B']['Recall@10']:.3f}   "
                  f"MRR {overall['A']['MRR']:.3f} -> {overall['B']['MRR']:.3f}")
            moved = {c: by_cat["B"][c] - by_cat["A"][c] for c in by_cat["A"]}
            cat_lines.append(f"- {aid} {source}: " + ", ".join(f"{c} {by_cat['A'][c]:.2f}->{by_cat['B'][c]:.2f}"
                                                                for c in sorted(moved, key=lambda c: -abs(moved[c]))))
    out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_ablations.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines + cat_lines) + "\n", encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
