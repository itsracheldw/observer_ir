"""Evaluation harness: load -> run -> score -> report.

    python eval/harness.py                          # all three baselines on the dev set
    python eval/harness.py --models bm25 tfidf      # skip the MiniLM download
    python eval/harness.py --split test             # held-out test set (milestones only)
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from metrics import aggregate, score_example
from retrievers import MODELS, TOP_K, CHUNK_WORDS, OVERLAP, MINILM

ROOT = Path(__file__).resolve().parent.parent


# ---- 1. Data loader ------------------------------------------------------------
def load_jsonl(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# ---- 2. Model runner -----------------------------------------------------------
def run_model(example, model_fn):
    """Call the model on one input; record errors as data so one bad example doesn't stop the run."""
    try:
        return {"output": model_fn(example["input"]), "error": None}
    except Exception as e:
        return {"output": [], "error": str(e)}


# ---- 3 + 4. Score and report ----------------------------------------------------
def print_table(title, rows, cols):
    print(f"\n{title}")
    print(f"{'':<14}" + "".join(f"{c:>11}" for c in cols))
    for name, vals in rows.items():
        print(f"{name:<14}" + "".join(f"{vals.get(c, float('nan')):>11.3f}" for c in cols))


def md_table(rows, cols, first="model"):
    lines = [f"| {first} | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, vals in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{vals[c]:.3f}" if c in vals else "-" for c in cols) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    parser.add_argument("--corpus", default=ROOT / "data/corpus.jsonl")
    parser.add_argument("--golden", default=ROOT / "data/golden_set.jsonl")
    args = parser.parse_args()

    corpus = list(load_jsonl(args.corpus))
    examples = [e for e in load_jsonl(args.golden) if args.split == "all" or e["split"] == args.split]
    categories = sorted({e["category"] for e in examples})
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    n_patients = len({d.get("patient_id", d["doc_id"]) for d in corpus})
    data_line = f"{len(corpus)} visits ({n_patients} patients)"
    print(f"{data_line} | {len(examples)} {args.split} queries | models: {', '.join(args.models)}")

    per_example, overall, by_category = [], {}, {}
    for name in args.models:
        model_fn = MODELS[name](corpus)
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

    metric_names = list(next(iter(overall.values())).keys())
    print_table("Overall", overall, metric_names)
    print_table("nDCG@10 by category", {c: {m: by_category[m][c] for m in args.models} for c in categories}, args.models)

    # results files: per-example scores (for error analysis), a summary to paste, and a running history
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    per_path = out / f"{stamp}_{args.split}_per_example.csv"
    with open(per_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=per_example[0].keys())
        w.writeheader()
        w.writerows(per_example)
    summary = [f"# Results: {args.split} set, {stamp}\n",
               f"{len(examples)} queries, {data_line}. Chunks: {CHUNK_WORDS} words, {OVERLAP} overlap. "
               f"Top {TOP_K} visits per query. Dense model: `{MINILM}`.\n",
               "## Overall\n", md_table(overall, metric_names),
               "\n## nDCG@10 by category\n",
               md_table({c: {m: by_category[m][c] for m in args.models} for c in categories}, args.models, "category")]
    (out / f"{stamp}_{args.split}_summary.md").write_text("\n".join(summary) + "\n")
    history = out / "history.csv"
    new = not history.exists()
    with open(history, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "split", "model", "n_queries"] + metric_names)
        for name, vals in overall.items():
            w.writerow([stamp, args.split, name, len(examples)] + [f"{vals[m]:.4f}" for m in metric_names])
    print(f"\nwrote {per_path.name}, {stamp}_{args.split}_summary.md, and appended history.csv in results/")


if __name__ == "__main__":
    main()
