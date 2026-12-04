"""Same-copy check (protocol 2.1, build checklist step 2): count the data on the Databricks copy and the local copy.

Standalone (pandas only), so the same file runs in a Databricks notebook and on the Mac:

    python scripts/count_rows.py --tables data/Tables --transcripts data/Transcripts --out counts_local.csv
    # on Databricks: the same, with the workspace folders, writing counts_databricks.csv
    python scripts/count_rows.py --compare counts_databricks.csv counts_local.csv

Counts per visit: rows per table (tables keyed by visit_occurrence_id; visit_occurrence by id), lab rows after the
window of section 2.1 (the labeling notebook's rule), and transcript rows. The visits are the first 104 transcript
files by ID, as the labeling notebook takes them. The output holds table names, visit IDs and counts, never a value.
"""
import argparse
import csv
import glob
import os
import sys

EXCLUDE = {"audit_logs.csv", "observation.csv", "concept.csv", "person.csv", "provider.csv", "labs.csv"}
N_VISITS, DAYS_BEFORE, DAYS_AFTER = 104, 365, 30


def to_id(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def as_day(col):
    import pandas as pd
    try:
        d = pd.to_datetime(col, errors="coerce", utc=True, format="mixed")
    except (TypeError, ValueError):
        d = pd.to_datetime(col, errors="coerce", utc=True)
    return d.dt.tz_localize(None).dt.normalize()


def read(path):
    import pandas as pd
    with open(path, "rb") as fh:
        is_xlsx = fh.read(2) == b"PK"
    return (pd.read_excel if is_xlsx else pd.read_csv)(path, dtype=str).fillna("")


def count(tables, transcripts):
    files = {}
    for p in sorted(glob.glob(f"{transcripts}/*.xlsx")) + sorted(glob.glob(f"{transcripts}/*.csv")):
        vid = to_id(os.path.splitext(os.path.basename(p))[0])
        if vid is not None:
            files[vid] = p
    visits = sorted(files)[:N_VISITS]
    rows = [("visits", "", "", len(visits))] + [("visit_id", "", v, 1) for v in visits]
    for path in sorted(glob.glob(f"{tables}/*.csv")):
        name = os.path.basename(path)
        if name in EXCLUDE:
            continue
        df = read(path)
        key = "id" if name == "visit_occurrence.csv" else "visit_occurrence_id"
        if key not in df.columns:
            continue
        n = df[key].map(to_id).value_counts()
        rows += [("table_rows", name, v, int(n.get(v, 0))) for v in visits]
    labs_path, vo_path = f"{tables}/labs.csv", f"{tables}/visit_occurrence.csv"
    if os.path.exists(labs_path) and os.path.exists(vo_path):
        labs = read(labs_path)
        labs = labs.assign(_pid=labs["person_id"].map(to_id), _odate=as_day(labs["ordering_date_shifted"]),
                           _row=range(len(labs)))
        vo = read(vo_path)
        vo = vo.assign(_vid=vo["id"].map(to_id), _pid=vo["person_id"].map(to_id), _vdate=as_day(vo["visit_start_date"]))
        vo = vo[vo["_vid"].isin(visits)]
        m = vo[["_vid", "_pid", "_vdate"]].merge(labs, on="_pid")
        m = m[(m["_odate"] - m["_vdate"]).dt.days.between(-DAYS_BEFORE, DAYS_AFTER)]
        m = m.sort_values(["_vid", "_odate", "_row"]).drop_duplicates(["_vid", "procedure_name", "comp_result_name"],
                                                                      keep="last")
        n = m["_vid"].value_counts()
        rows += [("lab_rows_in_window", "labs.csv", v, int(n.get(v, 0))) for v in visits]
    for v in visits:
        rows.append(("transcript_rows", "", v, len(read(files[v]))))
    return rows


def load(path):
    """{(kind, table, visit): count} from a counts CSV."""
    with open(path, encoding="utf-8", newline="") as fh:
        return {(r["kind"], r["table"], r["visit"]): r["count"] for r in csv.DictReader(fh)}


def differences(a, b):
    """(number of counts compared, [mismatches]) between two counts CSVs; each mismatch is a dict of kind, table,
    visit and the two counts ("missing" if one file lacks it). Numbers and IDs only."""
    x, y = load(a), load(b)
    keys = sorted(set(x) | set(y))
    diff = [{"kind": k[0], "table": k[1], "visit": k[2], "a": x.get(k, "missing"), "b": y.get(k, "missing")}
            for k in keys if x.get(k) != y.get(k)]
    return len(keys), diff


def compare(a, b):
    n, diff = differences(a, b)
    print(f"{n} counts compared; {len(diff)} differ")
    for d in diff[:50]:
        print(f"  {d['kind']} {d['table']} visit {d['visit']}: {d['a']} vs {d['b']}")
    return 1 if diff else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables")
    ap.add_argument("--transcripts")
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        sys.exit(compare(*args.compare))
    if not (args.tables and args.transcripts and args.out):
        sys.exit("give --tables, --transcripts and --out (or --compare A B)")
    rows = count(args.tables, args.transcripts)
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "table", "visit", "count"])
        w.writerows(rows)
    print(f"wrote {len(rows)} counts for {rows[0][3]} visits to {args.out}")


if __name__ == "__main__":
    main()
