"""Evaluation harness: load -> run -> score -> report.

    python eval/harness.py                          # all three baselines, real and synthetic visits, dev queries
    python eval/harness.py --models bm25 tfidf      # skip the MiniLM download
    python eval/harness.py --source real            # only the real visits (or: --source synthetic)
    python eval/harness.py --split test             # held-out test queries (milestones only)

Data lives in data/Tables (OMOP-style CSVs). Real visits have IDs below 900001; synthetic rows we added
start at 900001. Each source is scored only against its own visits and its own queries in
data/golden_set.jsonl, because the synthetic answer keys don't cover the real visits and vice versa.
"""
import argparse
import csv
import html
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from metrics import aggregate, score_example
from retrievers import MODELS, TOP_K, CHUNK_WORDS, OVERLAP, MINILM

ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_FROM = 900001
NOTE_ORDER = {"Progress Notes": 0, "Result Encounter Note": 1, "Patient Instructions": 2, "Addendum Note": 3}


# ---- 1. Data loader ------------------------------------------------------------
def read_table(tables, name):
    path = Path(tables) / f"{name}.csv"
    if not path.exists():
        return []
    csv.field_size_limit(10 ** 9)
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def clean(value):
    value = (value or "").strip()
    return "" if value.upper() in {"NULL", "NA", "NAN"} else value


def load_visits(tables):
    """One record per visit: its notes (progress notes first), diagnoses (primary first), codes and medications.
    Visits with neither a note nor a diagnosis are skipped."""
    visits = {r["id"]: r for r in read_table(tables, "visit_occurrence")}
    notes, conds, drugs = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in read_table(tables, "note"):
        notes[r["visit_occurrence_id"]].append(r)
    for r in read_table(tables, "condition_occurrence"):
        conds[r["visit_occurrence_id"]].append(r)
    for r in read_table(tables, "drug_exposure"):
        drugs[r["visit_occurrence_id"]].append(r)

    records = []
    for vid in sorted(set(notes) | set(conds), key=int):
        visit = visits.get(vid, {})
        person = clean(visit.get("person_id")) or next((n["person_id"] for n in notes[vid]), "")
        vnotes = sorted(notes[vid], key=lambda n: (NOTE_ORDER.get(n["note_type"], 9), int(n["id"])))
        vconds = sorted(conds[vid], key=lambda c: c["is_primary_dx"] != "Y")
        records.append({
            "doc_id": f"V{vid}",
            "patient_id": f"P{person}" if person else "",
            "source": "synthetic" if int(vid) >= SYNTHETIC_FROM else "real",
            "visit_date": clean(visit.get("visit_start_date")),
            "diagnosis": "; ".join(clean(c["condition_source_value"]) for c in vconds if clean(c["condition_source_value"])),
            "icd_code": "; ".join(clean(c["concept_code"]) for c in vconds if clean(c["concept_code"])),
            "medications": "; ".join(clean(d["description"]) for d in drugs[vid] if clean(d["description"])),
            "text": "\n\n".join(f"[{n['note_type']}] {html.unescape(n['note_text']).strip()}" for n in vnotes if clean(n["note_text"])),
        })
    return records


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


def evaluate(source, visits, golden, args, stamp):
    corpus = [v for v in visits if v["source"] == source]
    examples = [e for e in golden if e["source"] == source and (args.split == "all" or e["split"] == args.split)]
    if not corpus or not examples:
        print(f"\n[{source}] no visits or queries, skipped")
        return
    categories = sorted({e["category"] for e in examples})
    data_line = f"{len(corpus)} {source} visits ({len({d['patient_id'] for d in corpus})} patients)"
    print(f"\n===== {data_line} | {len(examples)} {args.split} queries | models: {', '.join(args.models)}")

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
    tag = f"{stamp}_{source}_{args.split}"
    with open(out / f"{tag}_per_example.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=per_example[0].keys())
        w.writeheader()
        w.writerows(per_example)
    summary = [f"# Results: {source} visits, {args.split} queries, {stamp}\n",
               f"{len(examples)} queries, {data_line}. Chunks: {CHUNK_WORDS} words, {OVERLAP} overlap. "
               f"Top {TOP_K} visits per query. Dense model: `{MINILM}`.\n",
               "## Overall\n", md_table(overall, metric_names),
               "\n## nDCG@10 by category\n",
               md_table({c: {m: by_category[m][c] for m in args.models} for c in categories}, args.models, "category")]
    (out / f"{tag}_summary.md").write_text("\n".join(summary) + "\n")
    history = out / "history.csv"
    new = not history.exists()
    with open(history, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "source", "split", "model", "n_queries"] + metric_names)
        for name, vals in overall.items():
            w.writerow([stamp, source, args.split, name, len(examples)] + [f"{vals[m]:.4f}" for m in metric_names])
    print(f"\nwrote {tag}_per_example.csv and {tag}_summary.md, appended history.csv in results/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--source", nargs="+", default=["real", "synthetic"], choices=["real", "synthetic"])
    parser.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    parser.add_argument("--tables", default=ROOT / "data/Tables")
    parser.add_argument("--golden", default=ROOT / "data/golden_set.jsonl")
    args = parser.parse_args()

    visits = load_visits(args.tables)
    golden = list(load_jsonl(args.golden))
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    for source in args.source:
        evaluate(source, visits, golden, args, stamp)


if __name__ == "__main__":
    main()
