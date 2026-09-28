"""Initial error analysis: pull failing queries from the latest harness run into a sheet you tag by hand.

    python eval/error_analysis.py                  # latest dev run, all models
    python eval/error_analysis.py --threshold 0.6  # stricter definition of failure

A query "fails" for a model when nDCG@10 is below the threshold. The sheet shows what the model
returned next to what it should have returned. Fill in failure_pattern (e.g. negation, abbreviation,
temporal, family_history, needs_inference) and notes, then group the tags into 3 to 5 patterns.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="a results/*_per_example.csv file (default: the latest dev run)")
    parser.add_argument("--threshold", type=float, default=0.8)
    args = parser.parse_args()

    run = Path(args.run) if args.run else sorted((ROOT / "results").glob("*_dev_per_example.csv"))[-1]
    rows = list(csv.DictReader(open(run)))
    corpus = {d["doc_id"]: d for d in map(json.loads, open(ROOT / "data/corpus.jsonl"))}
    golden = {g["id"]: g for g in map(json.loads, open(ROOT / "data/golden_set.jsonl"))}

    def show(doc_id, expected):
        label = expected.get(doc_id, 0)
        return f"[{label}] {doc_id}: {corpus[doc_id]['text'][:90]}"

    failures = []
    for r in rows:
        if float(r["nDCG@10"]) >= args.threshold:
            continue
        expected = golden[r["id"]]["expected_output"]
        retrieved = r["top5"].split()[:3]
        missed = [d for d, g in expected.items() if g == 2 and d not in r["top5"].split()]
        failures.append({
            "model": r["model"], "id": r["id"], "category": r["category"], "query": r["query"],
            "nDCG@10": r["nDCG@10"], "MRR": r["MRR"],
            "retrieved_top3": "\n".join(show(d, expected) for d in retrieved),
            "strong_matches_not_in_top5": "\n".join(show(d, expected) for d in missed),
            "failure_pattern": "", "notes": "",
        })

    out = ROOT / "results" / run.name.replace("_per_example.csv", "_failures.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(failures[0].keys()) if failures else ["model"])
        w.writeheader()
        w.writerows(failures)

    print(f"{len(failures)} failing (model, query) pairs with nDCG@10 < {args.threshold} in {run.name}")
    counts = Counter((f["model"], f["category"]) for f in failures)
    models = sorted({f["model"] for f in failures})
    cats = sorted({f["category"] for f in failures})
    print(f"\n{'failures':<14}" + "".join(f"{m:>9}" for m in models))
    for c in cats:
        print(f"{c:<14}" + "".join(f"{counts[(m, c)]:>9}" for m in models))
    print(f"\nwrote {out.relative_to(ROOT)}; fill in failure_pattern and notes for each row")


if __name__ == "__main__":
    main()
