"""Initial error analysis: pull failing queries from the latest harness run into a sheet you tag by hand.

    python eval/error_analysis.py                  # latest dev run for real and synthetic visits
    python eval/error_analysis.py --source real    # only one source
    python eval/error_analysis.py --threshold 0.6  # stricter definition of failure

A query "fails" for a model when nDCG@10 is below the threshold. The sheet shows what the model
returned next to what it should have returned. Fill in failure_pattern (e.g. negation, abbreviation,
temporal, family_history, needs_inference) and notes, then group the tags into 3 to 5 patterns.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

from harness import ROOT, load_jsonl, load_visits


def analyze(run, visits, golden, threshold):
    rows = list(csv.DictReader(open(run)))

    def show(doc_id, expected):
        visit = visits[doc_id]
        text = visit["text"].split("] ", 1)[-1] or visit["diagnosis"]
        return f"[{expected.get(doc_id, 0)}] {doc_id}: {text[:90]}"

    failures = []
    for r in rows:
        if float(r["nDCG@10"]) >= threshold:
            continue
        expected = golden[r["id"]]["expected_output"]
        top5 = r["top5"].split()
        missed = [d for d, g in expected.items() if g == 2 and d not in top5]
        failures.append({
            "model": r["model"], "id": r["id"], "category": r["category"], "query": r["query"],
            "nDCG@10": r["nDCG@10"], "MRR": r["MRR"],
            "retrieved_top3": "\n".join(show(d, expected) for d in top5[:3]),
            "strong_matches_not_in_top5": "\n".join(show(d, expected) for d in missed),
            "failure_pattern": "", "notes": "",
        })

    out = run.with_name(run.name.replace("_per_example.csv", "_failures.csv"))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(failures[0].keys()) if failures else ["model"])
        w.writeheader()
        w.writerows(failures)

    print(f"\n{len(failures)} failing (model, query) pairs with nDCG@10 < {threshold} in {run.name}")
    counts = Counter((f["model"], f["category"]) for f in failures)
    models = sorted({f["model"] for f in failures})
    print(f"{'failures':<14}" + "".join(f"{m:>9}" for m in models))
    for c in sorted({f["category"] for f in failures}):
        print(f"{c:<14}" + "".join(f"{counts[(m, c)]:>9}" for m in models))
    print(f"wrote {out.relative_to(ROOT)}; fill in failure_pattern and notes for each row")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="a results/*_per_example.csv file (default: latest dev run per source)")
    parser.add_argument("--source", nargs="+", default=["real", "synthetic"], choices=["real", "synthetic"])
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--tables", default=ROOT / "data/Tables")
    parser.add_argument("--golden", default=ROOT / "data/golden_set.jsonl")
    args = parser.parse_args()

    visits = {v["doc_id"]: v for v in load_visits(args.tables)}
    golden = {g["id"]: g for g in load_jsonl(args.golden)}
    runs = [Path(args.run)] if args.run else [
        sorted((ROOT / "results").glob(f"*_{source}_dev_per_example.csv"))[-1]
        for source in args.source if list((ROOT / "results").glob(f"*_{source}_dev_per_example.csv"))]
    if not runs:
        raise SystemExit("no dev runs found in results/; run eval/harness.py first")
    for run in runs:
        analyze(run, visits, golden, args.threshold)


if __name__ == "__main__":
    main()
