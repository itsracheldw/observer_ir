"""Import hand labels from one or two filled label-pool sheets into data/golden_set.jsonl.

    python eval/import_labels.py results/label_pool_A.csv                        # one labeler
    python eval/import_labels.py results/label_pool_A.csv results/label_pool_B.csv  # two labelers: agreement
    python eval/import_labels.py A.csv B.csv --adjudicated results/adjudicated.csv  # after settling disagreements

With two sheets it reports Cohen's kappa (agreement beyond chance) and writes the pairs the labelers disagree on to
results/label_disagreements_<timestamp>.csv. Fill its `label` column with the agreed answer and pass it as
--adjudicated. A query is updated only when every pooled pair for it has a label (or an agreed label).

Each updated query keeps its old code-based labels under `structured_expected_output`, and its `label_source`
records that the labels are now hand labels, so earlier results stay interpretable.
"""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.data import STRUCTURED as GOLDEN, load_jsonl  # noqa: E402


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {(r["query_id"], r["doc_id"]): r for r in csv.DictReader(f)}


def label(row):
    v = (row.get("label") or "").strip()
    return int(v) if v in ("0", "1") else None


def kappa(pairs):
    n = len(pairs)
    if not n:
        return float("nan")
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sheets", nargs="+")
    p.add_argument("--adjudicated")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    sheets = [read(s) for s in a.sheets[:2]]
    final = {}
    if len(sheets) == 2:
        both = [(k, label(sheets[0][k]), label(sheets[1].get(k, {}))) for k in sheets[0]]
        both = [(k, x, y) for k, x, y in both if x is not None and y is not None]
        print(f"Cohen's kappa on {len(both)} pairs labeled by both: {kappa([(x, y) for _, x, y in both]):.2f} "
              f"(0.6-0.8 substantial, >0.8 near-perfect)")
        disagree = [k for k, x, y in both if x != y]
        adj = {k: label(r) for k, r in read(a.adjudicated).items()} if a.adjudicated else {}
        for k, x, y in both:
            final[k] = x if x == y else adj.get(k)
        open_ = [k for k in disagree if adj.get(k) is None]
        if open_:
            out = ROOT / "results" / f"label_disagreements_{datetime.now():%Y-%m-%d_%H%M%S}.csv"
            with open(out, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(sheets[0][open_[0]].keys()))
                w.writeheader()
                for k in open_:
                    w.writerow({**sheets[0][k], "label": "", "notes": f"A={label(sheets[0][k])} B={label(sheets[1][k])}"})
            print(f"{len(open_)} disagreements to settle: {out.relative_to(ROOT)} (fill `label`, pass with --adjudicated)")
    else:
        final = {k: label(r) for k, r in sheets[0].items()}

    by_query = {}
    for (qid, doc), v in final.items():
        by_query.setdefault(qid, {})[doc] = v
    golden = load_jsonl(GOLDEN)
    updated = []
    for e in golden:
        labels = by_query.get(e["id"])
        if not labels or any(v is None for v in labels.values()):
            continue
        e.setdefault("structured_expected_output", e["expected_output"])
        e["expected_output"] = {d: 1 for d, v in sorted(labels.items()) if v == 1}
        e["label_source"] = (f"hand labels on pooled top results ({len(labels)} pairs, "
                             f"{'2 labelers + adjudication' if len(sheets) == 2 else '1 labeler'}), {datetime.now():%Y-%m-%d}")
        updated.append(f"{e['id']} ({len(e['expected_output'])} relevant)")
    print(f"{len(updated)} queries fully labeled: {', '.join(updated) or 'none'}")
    if updated and not a.dry_run:
        with open(GOLDEN, "w", encoding="utf-8") as f:
            for e in golden:
                f.write(json.dumps(e) + "\n")
        print(f"updated {GOLDEN.relative_to(ROOT)}; rerun eval/harness.py to score against the hand labels")


if __name__ == "__main__":
    main()
