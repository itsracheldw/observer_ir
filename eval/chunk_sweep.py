"""Chunking experiments: chunk size x how chunk scores become a visit score, and how many candidates the reranker sees.

    python eval/chunk_sweep.py                      # BM25 and observer_sparse on dev queries
    python eval/chunk_sweep.py --dense qwen3        # also an embedding model (needs it downloaded)
    python eval/chunk_sweep.py --split test         # once, at milestones

Grid
    chunk size   128, 256, 384, 512, 768, 1024 words, or the whole visit as one chunk
    aggregation  max (best chunk), mean (average chunk), max_mean (half each), top75 (average of the top quarter)
    pool         how many fused candidates the context reranker re-scores: 10, 20, 50, all
    depth        how many candidates each retriever passes into fusion, per retriever: 5, 10, 20, 50, all for BM25
                 x the same for TF-IDF (or the --dense model), on the fused system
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
DENSE_SIZES = [128, 256, 384, 512]  # embedding models: longer chunks are cut at the model's input limit anyway, and
                                    # whole visits made a laptop run take many hours
DEPTHS = [5, 10, 20, 50, 1000]  # 1000 = every visit


def depth_grid(base, second, visits, examples):
    """nDCG@10 for every (BM25 depth, `second` depth) pair on a fused system. Returns markdown lines and the best cell."""
    name = lambda d: "all" if d >= 1000 else str(d)
    lines = [f"| BM25 \\ {second} | " + " | ".join(name(d) for d in DEPTHS) + " |", "|---" * (len(DEPTHS) + 1) + "|"]
    best, s = None, Searcher(visits, base)  # one index; depth is read at search time, so only it changes
    for d1 in DEPTHS:
        row = []
        for d2 in DEPTHS:
            s.cfg["depth"] = {"bm25": d1, second: d2}
            v = aggregate([score_example(s(e["input"]), e["expected_output"]) for e in examples])["nDCG@10"]
            row.append(v)
            if best is None or v > best[0]:
                best = (v, name(d1), name(d2))
        lines.append(f"| {name(d1)} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
        print(f"  depth bm25 {name(d1):<4} " + "  ".join(f"{second} {name(d2)} {v:.3f}" for d2, v in zip(DEPTHS, row)))
    return lines, best


def score(cfg, visits, examples):
    s = Searcher(visits, cfg)
    return aggregate([score_example(s(e["input"]), e["expected_output"]) for e in examples])["nDCG@10"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev", choices=["train", "dev", "test", "all"])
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
        for size in (DENSE_SIZES if key == "dense_chunk_words" else SIZES):
            row = []
            try:
                s = Searcher(visits, {**base, key: size})  # one index per chunk size: aggregation is read at search time
            except (ImportError, OSError) as e:
                print(f"  {name}: model unavailable ({type(e).__name__}); skipped")
                break
            for agg in AGGREGATIONS:
                s.cfg["agg"] = agg
                v = aggregate([score_example(s(e["input"]), e["expected_output"]) for e in examples])["nDCG@10"]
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
    lines += ["", "## Candidates per retriever (observer_sparse, 512 words, max)\n",
              "How many visits each retriever passes into reciprocal rank fusion. Rows: BM25; columns: TF-IDF. "
              "50 is the current default (max(k, pool)); \"all\" lets every visit with a matching word in.\n"]
    grid, cell = depth_grid(SYSTEMS["observer_sparse"], "tfidf", visits, examples)
    lines += grid + ["", f"Best: BM25 {cell[1]}, TF-IDF {cell[2]} ({cell[0]:.3f}).\n"]
    if a.dense:
        try:
            base = {**SYSTEMS["observer_sparse"], "methods": ["bm25", a.dense], "dense_chunk_words": 180}
            lines += [f"## Candidates per retriever (BM25 + {a.dense}, expand + rerank)\n"]
            grid, cell = depth_grid(base, a.dense, visits, examples)
            lines += grid + ["", f"Best: BM25 {cell[1]}, {a.dense} {cell[2]} ({cell[0]:.3f}).\n"]
        except (ImportError, OSError) as e:
            print(f"  {a.dense} depth grid skipped: model unavailable ({type(e).__name__})")
    lines += ["", "## Best setting per system\n", "| System | nDCG@10 | Chunk size | Aggregation |", "|---|---|---|---|"]
    lines += [f"| {n} | {v:.3f} | {label(s)} | {g} |" for n, (v, s, g) in best.items()]
    lines.append("\nWith 25 dev queries, differences under about 0.02 are within noise; prefer the simpler setting then.")
    out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_chunk_sweep.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
