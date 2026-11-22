"""Evaluation harness: load -> run -> score -> report.

    python eval/harness.py                                   # all systems, live Observer visits, dev queries
    python eval/harness.py --systems bm25 observer_sparse    # pick systems (names from core/retrieval.py SYSTEMS)
    python eval/harness.py --split test                      # held-out test queries (milestones only)

observer_ltr is trained on the dev queries, so its dev score here is in-sample (optimistic); use the
leave-one-query-out score from eval/train_ranker.py for dev, and the test split for an honest comparison.
Systems that need a local model (MiniLM, bge, e5, the cross-encoder) are skipped with a warning if it can't load.
Queries with no labels yet (expected_output is empty, e.g. negation queries awaiting hand labels) are skipped.
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.data import GOLDEN, TABLES, load_jsonl, load_visits  # noqa: E402
from core.retrieval import MINILM, NEEDS_DOWNLOAD, SYSTEMS, TOP_K, Searcher  # noqa: E402
from metrics import aggregate, score_example  # noqa: E402

DEFAULT_SYSTEMS = ["bm25", "tfidf", "minilm", "bge", "e5", "qwen3", "hybrid", "hybrid_qwen3", "observer", "observer_bge",
                   "observer_qwen3", "observer_sparse", "observer_mean", "agent_sparse", "observer_ce", "observer_ltr"]


def run_model(example, model_fn):
    """Call the model on one input; record errors as data so one bad example doesn't stop the run."""
    try:
        return {"output": model_fn(example["input"]), "error": None}
    except Exception as e:
        return {"output": [], "error": str(e)}


def print_table(title, rows, cols):
    width = max(11, *(len(c) + 2 for c in cols))
    print(f"\n{title}")
    print(f"{'':<17}" + "".join(f"{c:>{width}}" for c in cols))
    for name, vals in rows.items():
        print(f"{name:<17}" + "".join(f"{vals.get(c, float('nan')):>{width}.3f}" for c in cols))


def md_table(rows, cols, first="system"):
    lines = [f"| {first} | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, vals in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{vals[c]:.3f}" if c in vals else "-" for c in cols) + " |")
    return "\n".join(lines)


def evaluate(systems, corpus, examples, verbose=True):
    """Score each named system (or {name: config}) on the examples. Returns overall, by_category, per_example."""
    configs = systems if isinstance(systems, dict) else {s: SYSTEMS[s] for s in systems}
    categories = sorted({e["category"] for e in examples})
    overall, by_category, per_example = {}, {}, []
    for name, cfg in configs.items():
        try:
            model_fn = Searcher(corpus, cfg)
        except (ImportError, OSError) as e:
            if verbose:
                print(f"  skipping {name}: {e.__class__.__name__} (a local model it needs could not be loaded: "
                      f"run once with internet access to download it)")
            continue
        scores = []
        for ex in examples:
            result = run_model(ex, model_fn)
            s = score_example(result["output"], ex["expected_output"])
            scores.append(s)
            per_example.append({"model": name, "id": ex["id"], "category": ex["category"], "bucket": ex["bucket"],
                                "query": ex["input"], **{k: round(v, 4) for k, v in s.items()},
                                "top5": " ".join(result["output"][:5]), "error": result["error"] or ""})
        overall[name] = aggregate(scores)
        by_category[name] = {c: aggregate([s for s, ex in zip(scores, examples) if ex["category"] == c])["nDCG@10"]
                             for c in categories}
    return overall, by_category, per_example


def run_source(source, visits, golden, args, stamp):
    corpus = [v for v in visits if v["source"] == source]
    examples = [e for e in golden if e["source"] == source and e["expected_output"]
                and (args.split == "all" or e["split"] == args.split)]
    pending = [e["id"] for e in golden if e["source"] == source and not e["expected_output"]]
    if not corpus or not examples:
        print(f"\n[{source}] no visits or queries, skipped")
        return
    data_line = f"{len(corpus)} {source} visits ({len({d['patient_id'] for d in corpus})} patients)"
    print(f"\n===== {data_line} | {len(examples)} {args.split} queries" + (f" | skipped, awaiting labels: {', '.join(pending)}" if pending else ""))
    overall, by_category, per_example = evaluate(args.systems, corpus, examples)
    if not overall:
        return
    systems = list(overall)
    categories = sorted({e["category"] for e in examples})
    metric_names = list(next(iter(overall.values())).keys())
    cat_rows = {c: {m: by_category[m][c] for m in systems} for c in categories}
    print_table("Overall", overall, metric_names)
    print_table("nDCG@10 by category", cat_rows, systems)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    tag = f"{stamp}_{source}_{args.split}"
    with open(out / f"{tag}_per_example.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=per_example[0].keys())
        w.writeheader()
        w.writerows(per_example)
    configs = "\n".join(f"- `{s}`: {SYSTEMS[s]}" for s in systems)
    summary = [f"# Results: {source} visits, {args.split} queries, {stamp}\n",
               f"{len(examples)} queries, {data_line}. Top {TOP_K} visits per query. Dense model: `{MINILM}`.\n",
               "## Overall\n", md_table(overall, metric_names), "\n## nDCG@10 by category\n",
               md_table(cat_rows, systems, "category"), "\n## Configurations\n", configs]
    (out / f"{tag}_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    history = out / "history.csv"
    new = not history.exists()
    with open(history, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "source", "split", "model", "n_queries"] + metric_names)
        for name, vals in overall.items():
            w.writerow([stamp, source, args.split, name, len(examples)] + [f"{vals[m]:.4f}" for m in metric_names])
    print(f"\nwrote {tag}_per_example.csv and {tag}_summary.md, appended history.csv in results/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--systems", nargs="+", default=DEFAULT_SYSTEMS, choices=list(SYSTEMS))
    parser.add_argument("--source", nargs="+", default=["real"], choices=["real"])
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test", "all"])
    parser.add_argument("--tables", default=TABLES)
    parser.add_argument("--golden", default=GOLDEN)
    args = parser.parse_args()

    visits, golden = load_visits(args.tables), load_jsonl(args.golden)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    for source in args.source:
        run_source(source, visits, golden, args, stamp)


if __name__ == "__main__":
    main()
