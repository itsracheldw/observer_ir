"""Score search systems on Rachel's reviewed silver standard (data/silver_standard.jsonl), and compare her labels with
the structured-field labels in data/golden_set.jsonl.

    python eval/silver_eval.py                               # observer_sparse and observer_ltr, confirmed questions
    python eval/silver_eval.py --status confirmed partial    # also the "transcript needed" questions
    python eval/silver_eval.py --systems bm25 observer_ltr

Why: these labels come from a person reading the visits, not from the diagnosis / medication rules that also feed
the chunk header and the re-ranker. So they test how much of the gain is real and how much imitates the rules (the
circularity noted in docs/APPENDIX_SCORING.md A1). Nothing is tuned on them: they are an extra held-out check.

The file lists the visits Rachel confirmed for each question; other visits count as not relevant, so precision is a
lower bound. Visits not in the loaded export are dropped from the labels and counted in the report. Questions whose
evidence is only in the surveys (status survey_only) are left out by default, since the system doesn't load them.
The report holds IDs and numbers only.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from core.data import STRUCTURED, TABLES, fingerprint, load_jsonl, load_visits  # noqa: E402
from harness import evaluate, md_table  # noqa: E402
from import_silver_standard import used_for  # noqa: E402

SILVER = ROOT / "data" / "silver_standard.jsonl"
# Silver question -> golden question asking about the same concept, for the label agreement table.
SAME_CONCEPT = {
    "A-CON-01": "L01", "A-TOK-01": "L01", "A-CON-02": "L02", "A-FMT-09": "L02",
    "A-TMP-01": "L03", "A-CLS-13": "L29", "A-REG-05": "L10", "A-CLS-11": "L11", "A-FMT-07": "L15",
    "A-CLS-01": "L17", "A-CLS-03": "L19", "A-CLS-04": "L20", "A-CNV-02": "L22", "A-ABR-03": "L23",
    "A-INF-01": "L27", "A-INF-02": "L28", "A-REG-01": "N12", "A-REG-06": "N09",
}


def positives(example):
    return {v for v, rel in example["expected_output"].items() if rel}


def restrict(examples, visit_ids):
    """Drop labeled visits that aren't in the loaded export; returns kept examples and the number of dropped IDs."""
    kept, dropped = [], 0
    for e in examples:
        labels = {v: r for v, r in e["expected_output"].items() if v in visit_ids}
        dropped += len(e["expected_output"]) - len(labels)
        if any(labels.values()):
            kept.append({**e, "expected_output": labels})
    return kept, dropped


def agreement(silver, golden):
    """Per concept pair: visits both label relevant, only Rachel, only the rules, and Jaccard overlap."""
    by_id = {e["id"]: e for e in golden}
    rows = {}
    for sid, gid in SAME_CONCEPT.items():
        s = next((e for e in silver if e["id"] == sid), None)
        g = by_id.get(gid)
        if not s or not g or not positives(s) or not positives(g):
            continue
        a, b = positives(s), positives(g)
        rows[f"{sid} / {gid}"] = {"both": len(a & b), "silver only": len(a - b), "rules only": len(b - a),
                                  "Jaccard": len(a & b) / len(a | b)}
    return rows


def agreement_table(rows):
    lines = ["| silver / golden | both | silver only | rules only | Jaccard |", "|---|---|---|---|---|"]
    lines += [f"| {k} | {r['both']} | {r['silver only']} | {r['rules only']} | {r['Jaccard']:.2f} |" for k, r in rows.items()]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--systems", nargs="+", default=["observer_sparse", "observer_ltr"])
    parser.add_argument("--status", nargs="+", default=["confirmed"], choices=["confirmed", "partial", "survey_only"])
    parser.add_argument("--silver", default=SILVER)
    parser.add_argument("--tables", default=TABLES)
    args = parser.parse_args()

    silver = load_jsonl(args.silver)
    visits = load_visits(Path(args.tables))
    trained = used_for({"train", "dev"})  # copied into golden train / dev questions: no longer held out
    examples, dropped = restrict([e for e in silver if e["status"] in args.status and e["id"] not in trained],
                                 {v["doc_id"] for v in visits})
    print(f"left out (now golden train / dev labels): {', '.join(sorted(trained)) or 'none'}")
    print(f"{len(examples)} questions ({', '.join(args.status)}), {len(visits)} visits; "
          f"{dropped} labeled visit IDs not in the export were dropped")
    overall, by_category, _ = evaluate(args.systems, visits, examples)
    if not overall:
        sys.exit("no system could be built")
    metrics = list(next(iter(overall.values())))
    categories = sorted({e["category"] for e in examples})
    counts = {c: sum(e["category"] == c for e in examples) for c in categories}
    cat_rows = {f"{c} ({counts[c]})": {s: by_category[s][c] for s in overall} for c in categories}
    agree = agreement(silver, load_jsonl(STRUCTURED))
    print(md_table(overall, metrics), "\n", md_table(cat_rows, list(overall), "category (questions)"), sep="")

    stamp = datetime.now().strftime("%Y-%m-%d")
    lines = [f"# Silver standard (Rachel's reviewed labels), {stamp}\n",
             f"{len(examples)} questions with status {', '.join(args.status)}; {len(visits)} visits; data "
             f"fingerprint `{fingerprint(Path(args.tables))}`. {dropped} labeled visit IDs not in the export were "
             "dropped. Left out because they now label golden train / dev questions: "
             f"{', '.join(sorted(trained)) or 'none'}. Only the visits Rachel confirmed count as relevant, so precision is a lower bound. Not used "
             "to fit or tune anything.\n",
             "## Overall\n", md_table(overall, metrics),
             "\n## nDCG@10 by category\n", md_table(cat_rows, list(overall), "category (questions)"),
             "\n## Label agreement with the structured-field labels\n",
             "Same concept in both sets: visits both call relevant, only Rachel, only the rules.\n",
             agreement_table(agree)]
    out = ROOT / "results" / f"{stamp}_silver_standard.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
