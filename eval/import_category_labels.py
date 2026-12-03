"""Turn Rachel's relevance labels for the category query set into the main answer key, data/golden_category.jsonl.

    python eval/import_category_labels.py path/to/labels.xlsx            # show what it would write
    python eval/import_category_labels.py path/to/labels.xlsx --write    # write data/golden_category.jsonl
    python eval/import_category_labels.py path/to/labels.csv --write     # a CSV export of the same sheet works too

The queries come from data/category_queries.csv: 200 queries = 8 categories x 5 topic areas x 5 wordings (clinical,
lay, long_sentence, shorthand, misspelling). Each topic (e.g. PLN01, chest pain) is one information need asked five
ways, and all five wordings of a topic share a split (dev 24 topics / test 16 topics, fixed in the file).

The label sheet has one row per query, keyed by query_id (Q001 ... Q200), and one column per visit: visit_<n>, V<n> or
just <n> (our visit V<n>). Each cell is 1 (relevant), 0 (not relevant) or -1 / "unsure". Other columns (query text,
category, notes) are ignored: the query text, category, topic, wording and split always come from
data/category_queries.csv, so the sheet can't drift from the query file.

What is kept:
- 1 and 0 labels. "unsure" is left out: the visit counts as unjudged, which the metrics treat as not relevant.
- Queries with at least one relevant visit (nDCG is undefined without one); the others are listed, per category.
Every record is marked restrict_to_export, so core.data.load_jsonl drops labels for visits that are not in the local
export. The file holds query wording and visit IDs only.
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.data import CATEGORY_KEY, CATEGORY_QUERIES  # noqa: E402

SOURCE = "Rachel, relevance labels for the category query set (unsure left out)"
UNSURE = {"-1", "unsure", "?"}


def load_queries(path=CATEGORY_QUERIES):
    """{query_id: row} from the category query file, in file order."""
    with open(path, encoding="utf-8", newline="") as f:
        return {r["query_id"].strip(): {k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)}


def visit_id(header):
    """V<n> for a visit column header (visit_12, V12, 12), else None."""
    m = re.fullmatch(r"(?:visit_?|v)?\s*(\d+)", str(header).strip(), re.I)
    return f"V{int(m.group(1))}" if m else None


def read_rows(path):
    """The sheet as a list of rows (first row = headers), from .xlsx or .csv."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook
        return [list(r) for r in load_workbook(path, read_only=True, data_only=True).worksheets[0].iter_rows(values_only=True)]
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def read_labels(path):
    """{query_id: ({visit: 0/1}, unsure count)} from the label sheet."""
    rows = read_rows(path)
    head = [str(h).strip() if h is not None else "" for h in rows[0]]
    try:
        qcol = next(i for i, h in enumerate(head) if h.lower() in ("query_id", "id", "qid"))
    except StopIteration:
        raise SystemExit("the sheet needs a query_id column (Q001 ... Q200)")
    vcols = {i: visit_id(h) for i, h in enumerate(head) if i != qcol and visit_id(h)}
    if not vcols:
        raise SystemExit("no visit columns found: expected headers like visit_12, V12 or 12")
    out = {}
    for r in rows[1:]:
        if qcol >= len(r) or r[qcol] in (None, ""):
            continue
        qid = str(r[qcol]).strip().upper()
        cells = {v: str(r[i]).strip().lower() if i < len(r) and r[i] is not None else "" for i, v in vcols.items()}
        cells = {v: c[:-2] if c.endswith(".0") else c for v, c in cells.items()}  # 1.0 from spreadsheets
        out[qid] = ({v: int(c) for v, c in cells.items() if c in ("0", "1")}, sum(c in UNSURE for c in cells.values()))
    return out


def build(queries, labels):
    """(records, report): one record per query with at least one relevant visit, in query-file order."""
    records, report = [], {"no_labels": [], "no_relevant": [], "unknown_ids": sorted(set(labels) - set(queries))}
    for qid, q in queries.items():
        if qid not in labels:
            report["no_labels"].append(qid)
            continue
        lab, unsure = labels[qid]
        if not any(lab.values()):
            report["no_relevant"].append(qid)
            continue
        records.append({"id": qid, "input": q["query"], "category": q["category"], "topic_id": q["topic_id"],
                        "topic_area": q["topic_area"], "subtopic": q["subtopic"], "wording": q["wording"],
                        "split": q["split"], "expected_output": dict(sorted(lab.items(), key=lambda kv: int(kv[0][1:]))),
                        "bucket": "category_set", "source": "real", "label_source": SOURCE, "unsure": unsure,
                        "restrict_to_export": True})
    return records, report


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sheet")
    ap.add_argument("--queries", default=str(CATEGORY_QUERIES))
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    queries = load_queries(a.queries)
    records, report = build(queries, read_labels(a.sheet))
    cats = Counter((e["category"], e["split"]) for e in records)
    print(f"{len(queries)} queries; kept {len(records)} "
          f"(dev {sum(e['split'] == 'dev' for e in records)}, test {sum(e['split'] == 'test' for e in records)})")
    for c in dict.fromkeys(q["category"] for q in queries.values()):
        print(f"  {c}: dev {cats[(c, 'dev')]}, test {cats[(c, 'test')]}")
    for k, label in (("no_labels", "not in the sheet"), ("no_relevant", "no relevant visit"),
                     ("unknown_ids", "in the sheet but not in the query file")):
        if report[k]:
            print(f"left out, {label}: {', '.join(report[k])}")
    if a.write:
        with open(CATEGORY_KEY, "w", encoding="utf-8") as f:
            for e in records:
                f.write(json.dumps(e) + "\n")
        print(f"wrote {CATEGORY_KEY.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
