"""Checks before any model runs (protocol section 7, steps 1-7). Prints counts, IDs and numbers only.

    python scripts/prerun_checks.py                                   # all checks
    python scripts/prerun_checks.py --databricks-counts results/runs/counts_databricks.csv   # adds the same-copy check
    python scripts/prerun_checks.py --no-tests                        # skips the unit-test run (step 7)
    python scripts/prerun_checks.py --no-token-check                  # skips the tokenizers (counts as not run)

1. Data fingerprint; SHA-256 of the query file and the label file. Lists the visits without a clinic note
   (reported, not a failure: the export has none for 12 visits, protocol 2.1).
2. Same-copy check: compares scripts/count_rows.py's counts from Databricks with this copy's, when given.
3. Label checks: 200 rows matching the query file; columns visit_1-visit_104; every cell 1, 0 or -1; the five wordings
   of each topic identical. Label profile: relevant and unsure visits per topic; topics with zero or one relevant.
4. Column check: every column the labeler sees is in the models' text, apart from the bare IDs.
5. Input sizes: the largest labeling call against the context limit, and the passage token check: every passage,
   inside each cross-encoder's full input (its prompt, the task text and the longest query), must fit 512 tokens
   under both the S5 and the S5b tokenizer; windows over it are split (protocol 3.1). Needs the two tokenizers
   (downloaded once from Hugging Face at the pinned revisions; tokenizer files only).
6. Evidence-source check: per topic, relevant visits in whose text none of the topic's words appear (the analyzed
   words of its five wordings, leaving out words found in more than half of the visits, which can't tell visits
   apart; a fixed cutoff, not chosen on the labels), with the exploratory split: terms only in notes or transcripts,
   and terms in the structured or lab sources. Repeat-run agreement: eval/label_repeat_agreement.py.
7. Unit tests: runs pytest and records whether every test passed.

Writes the files of docs/OUTPUTS.md sections 2 and 3: results/checks/prerun.json, data_profile.json and
evidence_sources.csv; results/labels/profile.csv and summary.json.
"""
import argparse
import csv
import importlib.util
import json
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import config                                                    # noqa: E402
from pipeline.data import column_check, load_corpus, read_csv, sha256_file, to_id   # noqa: E402
from pipeline.models import bm25                                               # noqa: E402
from pipeline.passages import build_passages, fits                             # noqa: E402
from pipeline.queries import load_queries                                      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
problems = []


def say(ok, text):
    """Print one check's result; a failed check is added to `problems`. Returns ok, for the JSON record."""
    print(("  ok    " if ok else "  FAIL  ") + text)
    if not ok:
        problems.append(text)
    return bool(ok)


def count_rows_module():
    """scripts/count_rows.py, imported by path (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("count_rows", Path(__file__).with_name("count_rows.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def label_checks(out):
    print("\n3. Label checks")
    if not config.LABELS_CSV.exists():
        out["label_checks"] = {"label_file": say(False, f"no label file at {config.show(config.LABELS_CSV)}")}
        return None
    with open(config.QUERIES_CSV, encoding="utf-8-sig", newline="") as fh:
        qrows = list(csv.DictReader(fh))
    with open(config.LABELS_CSV, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames
        lrows = list(reader)
    checks = {}
    checks["rows"] = say(len(lrows) == len(qrows) == 200,
                         f"{len(lrows)} label rows, {len(qrows)} query rows (200 expected)")
    same = [a["query_id"] == b["query_id"] and a["topic_id"] == b["topic_id"] and a["query"] == b["query"]
            for a, b in zip(qrows, lrows)]
    checks["query_match"] = say(all(same) and len(same) == len(qrows),
                                f"query IDs, topics and text match the query file: {sum(same)} rows")
    want = [f"visit_{i}" for i in range(1, config.N_VISITS + 1)]
    vcols = [c for c in cols if c.startswith("visit_")]
    checks["visit_columns"] = say(vcols == want,
                                  f"visit columns: {len(vcols)} (visit_1-visit_{config.N_VISITS} expected, in order)")
    bad = sum(1 for r in lrows for c in vcols if r[c].strip() not in ("1", "0", "-1"))
    checks["cell_values"] = say(bad == 0, f"cells not 1, 0 or -1: {bad}")
    by_topic = defaultdict(list)
    for r in lrows:
        by_topic[r["topic_id"]].append(tuple(r[c].strip() for c in vcols))
    differ = sorted(t for t, rows in by_topic.items() if len(set(rows)) > 1)
    checks["wordings_identical"] = say(not differ, f"topics whose wordings have different labels: {differ or 'none'}")
    out["label_checks"] = checks
    print("\n   label profile (topic: relevant / unsure visits)")
    profile = {}
    for t, rows in sorted(by_topic.items()):
        r = rows[0]
        profile[t] = {"relevant": r.count("1"), "not_relevant": r.count("0"), "unsure": r.count("-1")}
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


TEXT_KINDS = {"note", "transcript"}                  # evidence-source split (protocol 2.3): free text
STRUCTURED_KINDS = {"structured", "labs"}             # coded fields a database query could reach
# every other kind (the two surveys) counts as neither: a term found there means the visit is not "text only"


def source_terms(corpus, kinds=None):
    """{visit: analyzed words of its sources}, of the given source kinds only (None = every source)."""
    return {v: set(bm25.analyze("\n".join(s.text for s in corpus.docs[v] if kinds is None or s.kind in kinds)))
            for v in corpus.visits}


def evidence_check(corpus, labels, out, queries=None):
    print("\n6. Evidence-source check (relevant visits with none of the topic's words in their text)")
    if labels is None:
        print("   skipped: no label file")
        return
    by_topic, vcols = labels
    visit_terms = source_terms(corpus)
    text_terms, structured_terms = source_terms(corpus, TEXT_KINDS), source_terms(corpus, STRUCTURED_KINDS)
    words = topic_terms(queries or load_queries(), visit_terms)
    rows, review = [], {}
    for t in sorted(by_topic):
        terms = words.get(t, set())
        relevant = [int(c.split("_")[1]) for c, g in zip(vcols, by_topic[t]) if g == "1"]
        missing = [v for v in relevant if not (terms & visit_terms.get(v, set()))]
        other = {v: visit_terms.get(v, set()) - text_terms.get(v, set()) for v in relevant}
        text_only = [v for v in relevant if terms & text_terms.get(v, set()) and not (terms & other[v])]
        structured = [v for v in relevant if terms & structured_terms.get(v, set())]
        rows.append([t, len(relevant), len(missing), len(text_only), len(structured)])
        review[t] = missing
        flag = "  <- review" if relevant and len(missing) / len(relevant) >= 0.5 else ""
        print(f"   {t}: {len(missing)} of {len(relevant)} relevant visits{flag}; text only {len(text_only)}, "
              f"structured or lab match {len(structured)}")
    n_rel, n_text = sum(r[1] for r in rows), sum(r[3] for r in rows)
    print(f"   summed over topics: {n_text} of {n_rel} relevant visits have the topic's words only in text"
          + (f" ({n_text / n_rel:.0%})" if n_rel else ""))
    path = config.CHECKS_DIR / "evidence_sources.csv"
    write_csv(path, ["topic_id", "n_relevant", "n_relevant_no_term_in_any_source", "n_relevant_text_only",
                     "n_relevant_structured_match"], rows)
    out["evidence_no_term_visits"] = review                   # visit IDs to review (protocol 2.3)


def label_reports(labels, out, queries=None):
    """docs/OUTPUTS.md section 3: results/labels/profile.csv and summary.json, from the label profile."""
    if labels is None:
        return
    info = {}
    for q in queries or load_queries():
        info.setdefault(q.topic_id, (q.category, q.topic_area))
    profile = out["label_profile"]
    rows = [[t, *info.get(t, ("", "")), p["relevant"], p["not_relevant"], p["unsure"], p["relevant"] == 0,
             p["relevant"] == 1] for t, p in sorted(profile.items())]
    write_csv(config.LABEL_REPORTS_DIR / "profile.csv",
              ["topic_id", "question_type", "topic_area", "n_relevant", "n_not_relevant", "n_unsure",
               "excluded_zero_relevant", "one_relevant"], rows)
    rel = [p["relevant"] for p in profile.values()]
    write_json(config.LABEL_REPORTS_DIR / "summary.json", {
        "relevant_min": min(rel), "relevant_median": statistics.median(rel), "relevant_max": max(rel),
        "unsure_total": sum(p["unsure"] for p in profile.values()),
        "topics_excluded": out["topics_zero_relevant"], "topics_one_relevant": out["topics_one_relevant"]})


def data_profile(corpus):
    """docs/OUTPUTS.md section 2: numbers for the data slides. Counts only."""
    vids = set(corpus.visits)
    persons = set()
    vo_path = Path(config.TABLES_DIR) / "visit_occurrence.csv"
    if vo_path.exists():
        vo = read_csv(vo_path)
        persons = {to_id(p) for i, p in zip(vo["id"], vo["person_id"]) if to_id(i) in vids}
    words = [sum(len(s.text.split()) for s in corpus.docs[v]) for v in corpus.visits]
    rows = corpus.counts.get("rows", {})

    def pct(table):
        n = sum(1 for v in corpus.visits if rows.get(table, {}).get(v))
        return round(100 * n / len(corpus.visits), 1) if corpus.visits else None

    labs = [corpus.counts["lab_rows"].get(v, 0) for v in corpus.visits]
    cols = {t: len(c) for t, c in sorted(corpus.labeler_columns.items())}
    cols["transcripts"] = len(config.TRANSCRIPT_COLUMNS)
    return {
        "n_visits": len(corpus.visits), "n_patients": len(persons),
        "words_per_visit_mean": round(statistics.mean(words), 1) if words else None,
        "words_per_visit_min": min(words, default=None), "words_per_visit_max": max(words, default=None),
        "pct_visits_with_coded_diagnoses": pct("condition_occurrence.csv"),
        "pct_visits_with_procedures": pct("procedure_occurrence.csv"),
        "pct_visits_with_medications": pct("drug_exposure.csv"),
        "pct_visits_with_note": pct(config.NOTE_TABLE),
        "tables_used": sorted(cols), "columns_per_table": cols,
        "visits_with_labs": sum(1 for n in labs if n),
        "lab_rows_per_visit_median": statistics.median(labs) if labs else None,
        "lab_rows_per_visit_max": max(labs, default=None),
        "lab_column_count": len(corpus.labeler_columns.get(config.LABS_TABLE, [])),
    }


def labeling_tokens():
    """Largest labeling call's input tokens, from the notebook's usage log (protocol 2.3), or None if not there."""
    path = config.LABEL_USAGE_JSON
    if not path.exists():
        print(f"   labeling usage log not found ({config.show(path)}): download it next to the label file")
        return None
    usage = json.loads(path.read_text(encoding="utf-8"))
    tokens = [u.get("prompt_tokens") for u in usage.values() if u.get("prompt_tokens") is not None]
    return max(tokens) if tokens else None


def unit_tests():
    """Checklist step 7: run the unit tests; True if all pass."""
    r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or ["no output"])[-1]
    return say(r.returncode == 0, f"unit tests: {last}")


def token_check(corpus, out, run=True, queries=None, tokenizers=(None, None)):
    """Checklist step 5: split every passage until it fits 512 tokens under the S5 and S5b tokenizers, inside each
    model's full input (protocol 3.1). Returns the passages every model will use. If the tokenizers can't be loaded,
    or `run` is False, the check counts as not run (a problem), and the unsplit passages are returned."""
    print("   passage token check (S5 and S5b tokenizers)")
    if not run:
        say(False, "token check not run (--no-token-check)")
        out["token_check"] = None
        return build_passages(corpus)[0]
    try:
        from pipeline.models import neural
        limits, info = neural.token_limits(queries or load_queries(), *tokenizers)
    except (ImportError, OSError, ValueError) as e:
        say(False, f"token check not run: the tokenizers could not be loaded ({type(e).__name__})")
        out["token_check"] = None
        return build_passages(corpus)[0]
    passages, n_split = build_passages(corpus, limits=limits)
    over = sum(1 for p in passages if not fits(p.text, limits))      # only a single word longer than the budget
    ok = say(over == 0, f"every passage fits {info['limit']} tokens under both tokenizers: {n_split} windows split, "
                        f"{over} passages still over")
    out["token_check"] = {"pass": ok, **info, "windows_split": n_split, "passages_still_over": over}
    out["passages_split_for_token_limit"] = n_split
    return passages


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--databricks-counts", help="counts CSV written by scripts/count_rows.py on Databricks")
    ap.add_argument("--no-tests", action="store_true", help="skip the unit-test run (step 7)")
    ap.add_argument("--no-token-check", action="store_true", help="skip the tokenizers (the check counts as not run)")
    args = ap.parse_args()
    out = {}

    print("1. Fingerprint and file hashes")
    corpus = load_corpus()
    out["data_fingerprint"] = corpus.fingerprint
    out["queries_sha256"] = sha256_file(config.QUERIES_CSV)
    out["labels_sha256"] = sha256_file(config.LABELS_CSV) if config.LABELS_CSV.exists() else None
    for k in ("data_fingerprint", "queries_sha256", "labels_sha256"):
        print(f"   {k}: {out[k]}")
    out["n_visits_with_transcript"] = len(corpus.visits)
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
    profile = data_profile(corpus)
    print(f"   patients: {profile['n_patients']}; words per visit: mean {profile['words_per_visit_mean']}, "
          f"min {profile['words_per_visit_min']}, max {profile['words_per_visit_max']}")

    print("\n2. Same-copy check")
    out["same_copy_check"] = None
    if args.databricks_counts:
        cr = count_rows_module()
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "counts_local.csv"
            rows = cr.count(str(config.TABLES_DIR), str(config.TRANSCRIPTS_DIR))
            write_csv(local, ["kind", "table", "visit", "count"], rows)
            n, diff = cr.differences(args.databricks_counts, local)
        for d in diff[:50]:
            print(f"   {d['kind']} {d['table']} visit {d['visit']}: Databricks {d['a']} vs local {d['b']}")
        ok = say(not diff, f"Databricks and local counts agree ({n} counts compared, {len(diff)} differ)")
        out["same_copy_check"] = {"pass": ok, "n_compared": n, "mismatches": diff}
    else:
        print("   skipped: run scripts/count_rows.py on Databricks and pass --databricks-counts")

    labels = label_checks(out)
    label_reports(labels, out)

    print("\n4. Column check")
    missing = column_check(corpus)
    for table, cols in missing.items():
        print(f"   {table}: not in the models' text: {cols} (all empty in these visits, or a parity gap)")
    ok = say(not missing, "every column the labeler sees is in the models' text (apart from bare IDs)")
    out["column_check"] = {"pass": ok, "missing": missing}

    print("\n5. Input sizes")
    out["labeling_max_input_tokens"] = labeling_tokens()
    out["labeling_context_limit"] = config.LABELING_CONTEXT_LIMIT
    print(f"   largest labeling call: {out['labeling_max_input_tokens']} tokens; context limit: "
          f"{out['labeling_context_limit']} (config.LABELING_CONTEXT_LIMIT, from the Databricks model page)")
    out["passages_split_for_token_limit"] = None                      # set by the token check
    passages = token_check(corpus, out, run=not args.no_token_check)
    per_visit = [sum(1 for p in passages if p.visit == v) for v in corpus.visits]
    out["passages_total"] = len(passages)
    out["passages_median_per_visit"] = statistics.median(per_visit) if per_visit else None
    print(f"   passages: {len(passages)}, median per visit {out['passages_median_per_visit']}"
          + (" (after the token check)" if out["token_check"] else " (token check not run)"))

    evidence_check(corpus, labels, out)

    print("\n7. Unit tests")
    out["unit_tests_passed"] = None if args.no_tests else unit_tests()
    if args.no_tests:
        print("   skipped (--no-tests)")

    print("\n   Repeat-run agreement: python eval/label_repeat_agreement.py "
          "data/labels/query_visit_labels.csv data/labels/query_visit_labels_repeat.csv --out "
          f"{config.show(config.LABEL_REPORTS_DIR / 'repeat_agreement.json')}")

    out["problems"] = list(problems)
    path = config.CHECKS_DIR / "prerun.json"
    write_json(path, out)
    write_json(config.CHECKS_DIR / "data_profile.json", profile)
    print(f"\n{len(problems)} problem(s). Numbers written to {config.show(config.CHECKS_DIR)}/ "
          f"(prerun.json, data_profile.json, evidence_sources.csv) and {config.show(config.LABEL_REPORTS_DIR)}/")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
