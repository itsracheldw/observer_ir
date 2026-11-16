"""Chunking experiments: chunk size x how chunk scores become a visit score, and how many candidates the reranker sees.

    python eval/chunk_sweep.py                      # BM25 and observer_sparse on dev queries
    python eval/chunk_sweep.py --dense qwen3        # also an embedding model (needs it downloaded)
    python eval/chunk_sweep.py --split test         # once, at milestones

Grid
    chunk size   128, 256, 384, 512, 768, 1024 words, or the whole visit as one chunk
    aggregation  max (best chunk), mean (average chunk), max_mean (half each), top75 (average of the top quarter)
    pool         how many fused candidates the context reranker re-scores: 10, 20, 50, all
Writes results/<timestamp>_chunk_sweep.md with nDCG@10 for every cell and the best setting per system.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from core.data import fingerprint, load_jsonl, load_visits  # noqa: E402
from core.retrieval import AGGREGATIONS, SYSTEMS, Searcher  # noqa: E402
from metrics import aggregate, score_example  # noqa: E402

SIZES = [128, 256, 384, 512, 768, 1024, 100_000]


def score(cfg, visits, examples):
    s = Searcher(visits, cfg)
    return aggregate([score_example(s(e["input"]), e["expected_output"]) for e in examples])["nDCG@10"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    p.add_argument("--dense", choices=["minilm", "bge", "e5", "qwen3"])
    a = p.parse_args()
    visits = load_visits()
    examples = [e for e in load_jsonl() if e["expected_output"] and (a.split == "all" or e["split"] == a.split)]
    label = lambda n: "whole visit" if n >= 100_000 else f"{n} words"
    lines = [f"# Chunking experiments ({a.split}, {len(examples)} queries, nDCG@10), {datetime.now():%Y-%m-%d %H:%M}\n",
             f"Data {fingerprint()}. Rows: chunk size; columns: how a visit's chunk scores are combined.\n"]
    systems = {"bm25": ("chunk_words", SYSTEMS["bm25"]), "observer_sparse": ("chunk_words", SYSTEMS["observer_sparse"])}
    if a.dense:
        systems[a.dense] = ("dense_chunk_words", {**SYSTEMS["bm25"], "methods": [a.dense]})
    best = {}
    for name, (key, base) in systems.items():
        lines += [f"## {name}\n", "| Chunk size | " + " | ".join(AGGREGATIONS) + " |", "|---" * (len(AGGREGATIONS) + 1) + "|"]
        for size in SIZES:
            row = []
            for agg in AGGREGATIONS:
                try:
                    v = score({**base, key: size, "agg": agg}, visits, examples)
                except (ImportError, OSError) as e:
                    print(f"  {name}: model unavailable ({type(e).__name__}); skipped")
                    break
                row.append(v)
                if name not in best or v > best[name][0]:
                    best[name] = (v, size, agg)
            else:
                lines.append(f"| {label(size)} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
                print(f"  {name:<16} {label(size):<12} " + "  ".join(f"{agg} {v:.3f}" for agg, v in zip(AGGREGATIONS, row)))
                continue
            break
        lines.append("")
    lines += ["## Reranker pool (observer_sparse, 512 words, max)\n", "| Pool | nDCG@10 |", "|---|---|"]
    for pool in (10, 20, 50, 1000):
        v = score({**SYSTEMS["observer_sparse"], "pool": pool}, visits, examples)
        lines.append(f"| {'all' if pool == 1000 else pool} | {v:.3f} |")
        print(f"  pool {pool}: {v:.3f}")
    lines += ["", "## Best setting per system\n", "| System | nDCG@10 | Chunk size | Aggregation |", "|---|---|---|---|"]
    lines += [f"| {n} | {v:.3f} | {label(s)} | {g} |" for n, (v, s, g) in best.items()]
    lines.append("\nWith 25 dev queries, differences under about 0.02 are within noise; prefer the simpler setting then.")
    out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_chunk_sweep.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
