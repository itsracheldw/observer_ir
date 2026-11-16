"""Error analysis: pull failing queries from the latest harness run into a sheet you tag by hand.

    python eval/error_analysis.py                  # latest dev run
    python eval/error_analysis.py --threshold 0.6  # stricter definition of failure

A query "fails" for a system when nDCG@10 is below the threshold. The sheet shows what the system
returned next to what it should have returned. Fill in failure_pattern (e.g. negation, abbreviation,
temporal, family_history, needs_inference, label_gap) and notes, then group the tags into 3 to 5 patterns.
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.data import GOLDEN, TABLES, load_jsonl, load_visits  # noqa: E402


def analyze(run, visits, golden, threshold):
    rows = list(csv.DictReader(open(run, encoding="utf-8")))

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
        missed = [d for d, g in expected.items() if g == 1 and d not in top5]
        failures.append({
            "model": r["model"], "id": r["id"], "category": r["category"], "query": r["query"],
            "nDCG@10": r["nDCG@10"], "MRR": r["MRR"],
            "retrieved_top3": "\n".join(show(d, expected) for d in top5[:3]),
            "strong_matches_not_in_top5": "\n".join(show(d, expected) for d in missed),
            "failure_pattern": "", "notes": "",
        })

    out = run.with_name(run.name.replace("_per_example.csv", "_failures.csv"))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(failures[0].keys()) if failures else ["model"])
        w.writeheader()
        w.writerows(failures)

    print(f"\n{len(failures)} failing (system, query) pairs with nDCG@10 < {threshold} in {run.name}")
    counts = Counter((f["model"], f["category"]) for f in failures)
    systems = sorted({f["model"] for f in failures})
    print(f"{'failures':<14}" + "".join(f"{m[:15]:>16}" for m in systems))
    for c in sorted({f["category"] for f in failures}):
        print(f"{c:<14}" + "".join(f"{counts[(m, c)]:>16}" for m in systems))
    print(f"wrote {out.relative_to(ROOT)}; fill in failure_pattern and notes for each row")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="a results/*_per_example.csv file (default: latest dev run per source)")
    parser.add_argument("--source", nargs="+", default=["real"], choices=["real"])
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--tables", default=TABLES)
    parser.add_argument("--golden", default=GOLDEN)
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
