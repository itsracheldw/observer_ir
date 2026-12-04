"""Checks before any model runs (protocol section 7, steps 1 and 3-6). Prints counts, IDs and numbers only.

    python scripts/prerun_checks.py                                   # all checks
    python scripts/prerun_checks.py --databricks-counts counts_databricks.csv   # adds the same-copy comparison

1. Data fingerprint; SHA-256 of the query file and the label file. Lists the visits without a clinic note
   (reported, not a failure: the export has none for 12 visits, protocol 2.1).
2. Same-copy check: compares scripts/count_rows.py's counts from Databricks with this copy's, when given.
3. Label checks: 200 rows matching the query file; columns visit_1-visit_104; every cell 1, 0 or -1; the five wordings
   of each topic identical. Label profile: relevant and unsure visits per topic; topics with zero or one relevant.
4. Column check: every column the labeler sees is in the models' text, apart from the bare IDs.
5. Passage token check under the S5 and S5b tokenizers (added with the cross-encoders, build step 5; until then it
   is reported as not run). The labeling calls' input sizes are printed by the labeling notebook.
6. Evidence-source check: per topic, relevant visits in whose text none of the topic's words appear (the analyzed
   words of its five wordings, leaving out words found in more than half of the visits, which can't tell visits
   apart; a fixed cutoff, not chosen on the labels). Repeat-run agreement: eval/label_repeat_agreement.py.

Writes the numbers to results/prerun_checks.json for the protocol's records.
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import config                                                    # noqa: E402
from pipeline.data import column_check, load_corpus, sha256_file              # noqa: E402
from pipeline.models import bm25                                               # noqa: E402
from pipeline.queries import load_queries                                      # noqa: E402

problems = []


def say(ok, text):
    print(("  ok    " if ok else "  FAIL  ") + text)
    if not ok:
        problems.append(text)


def label_checks(out):
    print("\n3. Label checks")
    if not config.LABELS_CSV.exists():
        say(False, f"no label file at {config.show(config.LABELS_CSV)}")
        return None
    with open(config.QUERIES_CSV, encoding="utf-8-sig", newline="") as fh:
        qrows = list(csv.DictReader(fh))
    with open(config.LABELS_CSV, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames
        lrows = list(reader)
    say(len(lrows) == len(qrows) == 200, f"{len(lrows)} label rows, {len(qrows)} query rows (200 expected)")
    same = [a["query_id"] == b["query_id"] and a["topic_id"] == b["topic_id"] and a["query"] == b["query"]
            for a, b in zip(qrows, lrows)]
    say(all(same) and len(same) == len(qrows), f"query IDs, topics and text match the query file: {sum(same)} rows")
    want = [f"visit_{i}" for i in range(1, config.N_VISITS + 1)]
    vcols = [c for c in cols if c.startswith("visit_")]
    say(vcols == want, f"visit columns: {len(vcols)} (visit_1-visit_{config.N_VISITS} expected, in order)")
    bad = sum(1 for r in lrows for c in vcols if r[c].strip() not in ("1", "0", "-1"))
    say(bad == 0, f"cells not 1, 0 or -1: {bad}")
    by_topic = defaultdict(list)
    for r in lrows:
        by_topic[r["topic_id"]].append(tuple(r[c].strip() for c in vcols))
    differ = sorted(t for t, rows in by_topic.items() if len(set(rows)) > 1)
    say(not differ, f"topics whose wordings have different labels: {differ or 'none'}")
    print("\n   label profile (topic: relevant / unsure visits)")
    profile = {}
    for t, rows in sorted(by_topic.items()):
        r = rows[0]
        profile[t] = {"relevant": r.count("1"), "unsure": r.count("-1")}
    for t, p in profile.items():
        print(f"   {t}: {p['relevant']:3d} / {p['unsure']:3d}")
    zero = [t for t, p in profile.items() if p["relevant"] == 0]
    one = [t for t, p in profile.items() if p["relevant"] == 1]
    print(f"   topics with no relevant visit (excluded): {zero or 'none'}; with one (kept, checked): {one or 'none'}")
    out["label_profile"] = profile
    out["topics_zero_relevant"], out["topics_one_relevant"] = zero, one
    return {t: rows[0] for t, rows in by_topic.items()}, vcols


COMMON_SHARE = 0.5   # evidence check: words in more than this share of visits can't tell visits apart


def topic_terms(queries, visit_terms, common_share=COMMON_SHARE):
    """{topic_id: analyzed words of its wordings}, leaving out words found in more than `common_share` of visits."""
    df = defaultdict(int)
    for terms in visit_terms.values():
        for t in terms:
            df[t] += 1
    common = {t for t, n in df.items() if n > common_share * len(visit_terms)}
    words = defaultdict(set)
    for q in queries:
        words[q.topic_id].update(bm25.analyze(q.text))
    return {t: w - common for t, w in words.items()}


def evidence_check(corpus, labels, out, queries=None):
    print("\n6. Evidence-source check (relevant visits with none of the topic's words in their text)")
    if labels is None:
        print("   skipped: no label file")
        return
    by_topic, vcols = labels
    visit_terms = {v: set(bm25.analyze("\n".join(s.text for s in corpus.docs[v]))) for v in corpus.visits}
    words = topic_terms(queries or load_queries(), visit_terms)
    result = {}
    for t in sorted(by_topic):
        terms = words.get(t, set())
        relevant = [int(c.split("_")[1]) for c, g in zip(vcols, by_topic[t]) if g == "1"]
        missing = [v for v in relevant if not (terms & visit_terms.get(v, set()))]
        result[t] = {"relevant": len(relevant), "no_topic_word": len(missing), "visits": missing}
        flag = "  <- review" if relevant and len(missing) / len(relevant) >= 0.5 else ""
        print(f"   {t}: {len(missing)} of {len(relevant)} relevant visits{flag}")
    out["evidence_source"] = result


def token_check(corpus, out):
    """Checklist step 5: passages under the S5 and S5b tokenizers (protocol 3.1). Wired in with the cross-encoders
    (build step 5); until then it counts as not run, so the script cannot report every check as passed."""
    print("\n5. Passage token check (S5 and S5b tokenizers)")
    say(False, "token check not run yet: it is added with the cross-encoders (pipeline/models/neural.py)")
    out["token_check"] = None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--databricks-counts", help="counts CSV written by scripts/count_rows.py on Databricks")
    args = ap.parse_args()
    out = {}

    print("1. Fingerprint and file hashes")
    corpus = load_corpus()
    out["data_fingerprint"] = corpus.fingerprint
    out["query_file_sha256"] = sha256_file(config.QUERIES_CSV)
    out["label_file_sha256"] = sha256_file(config.LABELS_CSV) if config.LABELS_CSV.exists() else None
    for k in ("data_fingerprint", "query_file_sha256", "label_file_sha256"):
        print(f"   {k}: {out[k]}")
    say(len(corpus.visits) == config.N_VISITS, f"{len(corpus.visits)} visits with a transcript "
        f"(IDs {corpus.visits[0] if corpus.visits else '-'}-{corpus.visits[-1] if corpus.visits else '-'})")
    # Not every visit has a clinic note (protocol 2.1: the export holds none for 12 visits), so this is reported,
    # not failed. The labeler and the models see the same sources, and the data fingerprint catches a changed copy.
    no_note = [v for v in corpus.visits if not any(s.kind == "note" for s in corpus.docs[v])]
    print(f"   visits without a clinic note: {len(no_note)} {no_note or ''}".rstrip())
    out["visits_without_note"] = no_note
    with_labs = sum(1 for v in corpus.visits if corpus.counts["lab_rows"].get(v))
    lab_counts = sorted(corpus.counts["lab_rows"].values())
    print(f"   visits with labs in the window: {with_labs}; lab rows per visit: median "
          f"{lab_counts[len(lab_counts) // 2] if lab_counts else 0}, max {max(lab_counts) if lab_counts else 0}")

    print("\n2. Same-copy check")
    if args.databricks_counts:
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "counts_local.csv"
            script = Path(__file__).with_name("count_rows.py")
            subprocess.run([sys.executable, str(script), "--tables", str(config.TABLES_DIR), "--transcripts",
                            str(config.TRANSCRIPTS_DIR), "--out", str(local)], check=True)
            r = subprocess.run([sys.executable, str(script), "--compare", args.databricks_counts, str(local)])
        say(r.returncode == 0, "Databricks and local counts agree")
    else:
        print("   skipped: run scripts/count_rows.py on Databricks and pass --databricks-counts")

    labels = label_checks(out)

    print("\n4. Column check")
    missing = column_check(corpus)
    for table, cols in missing.items():
        print(f"   {table}: not in the models' text: {cols} (all empty in these visits, or a parity gap)")
    say(not missing, "every column the labeler sees is in the models' text (apart from bare IDs)")
    out["column_check_missing"] = missing

    token_check(corpus, out)

    evidence_check(corpus, labels, out)

    print("\n   Repeat-run agreement: python eval/label_repeat_agreement.py "
          "data/labels/query_visit_labels.csv data/labels/query_visit_labels_repeat.csv")
    print("   Labeling input sizes: the largest call, printed by the labeling notebook's last cell (and saved in "
          "llm_label_usage.json), vs the model's context limit, recorded in 2.3.")

    path = config.REPORTS_DIR / "prerun_checks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\n{len(problems)} problem(s). Numbers written to {config.show(path)}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
