"""Turn Rachel's LLM-assisted relevance labels (query x visit sheet) into the main answer key, data/golden_llm.jsonl.

    python eval/import_llm_labels.py path/to/query_labels_llm.xlsx            # show what it would write
    python eval/import_llm_labels.py path/to/query_labels_llm.xlsx --write    # write data/golden_llm.jsonl

The sheet has one row per query (query_id, query, category) and one column per visit (visit_<n> = our V<n>), each cell
1 (relevant), 0 (not relevant) or -1 ("unsure": the records and transcript can't settle it). Rachel made it with PennChat (Penn's
approved LLM), giving it each visit's structured records and transcript with a fixed prompt (docs/APPENDIX_SCORING.md A1c).

What is kept:
- Part A queries (1-140). Part B (141-154) asks about study-tracker metadata (provider, clinic, consent, surveys) that
  the search system does not hold, so it can't be scored.
- 1 and 0 labels. "unsure" is left out: the visit counts as unjudged, which the metrics treat as not relevant.
- Queries with at least one relevant visit (nDCG is undefined without one).

Split (train / dev / test, about 60 / 20 / 20 per category, seed 5980): queries with the same set of relevant visits
(e.g. "hypertension", "htn", "I10 OR high BP") go to the SAME split, so the re-ranker is never tested on a reworded copy
of a training question. Every record is marked restrict_to_export, so core.data.load_jsonl drops labels for visits that
are not in the local export (her sheet covers 226 visit numbers; the export has 104). The file holds query wording
and visit IDs only.
"""
import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "golden_llm.jsonl"
SEED = 5980
PART_A_LAST = 140
SOURCE = "Rachel, LLM-assisted relevance labels from records + transcript (unsure left out)"


def read_sheet(path):
    from openpyxl import load_workbook
    rows = list(load_workbook(path, read_only=True).worksheets[0].iter_rows(values_only=True))
    head = [str(h) for h in rows[0]]
    visits = [f"V{int(h.split('_')[1])}" for h in head[3:]]
    if not all(re.fullmatch(r"visit_\d+", h) for h in head[3:]):
        raise SystemExit("unexpected column headers: expected visit_<n> after query_id, query, category")
    out = []
    for r in rows[1:]:
        if r[0] is None:
            continue
        cells = [str(c).strip() if c is not None else "" for c in r[3:]]
        labels = {v: int(c) for v, c in zip(visits, cells) if c in ("0", "1")}
        out.append({"qid": int(str(r[0]).strip()), "query": str(r[1]).strip(), "category": str(r[2]).strip(),
                    "labels": labels, "unsure": sum(c == "-1" for c in cells)})
    return out


def slug(category):
    return re.sub(r"[^a-z0-9]+", "_", category.lower().split("(")[0]).strip("_")


def split(queries):
    """{qid: split}. Groups of queries with identical relevant sets share a split; ~20% dev, ~20% test per category."""
    groups = defaultdict(list)
    for q in queries:
        groups[(slug(q["category"]), frozenset(v for v, r in q["labels"].items() if r))].append(q["qid"])
    by_cat = defaultdict(list)
    for (cat, _), qids in groups.items():
        by_cat[cat].append(sorted(qids))
    rng, out = random.Random(SEED), {}
    for cat in sorted(by_cat):
        gs = sorted(by_cat[cat])
        rng.shuffle(gs)
        n_test = round(len(gs) * 0.2)
        n_dev = round(len(gs) * 0.2)
        for i, g in enumerate(gs):
            s = "test" if i < n_test else "dev" if i < n_test + n_dev else "train"
            out.update({q: s for q in g})
    return out


def build(rows):
    keep = [q for q in rows if q["qid"] <= PART_A_LAST and any(q["labels"].values())]
    splits = split(keep)
    return [{"id": f"R{q['qid']:03d}", "input": q["query"], "category": slug(q["category"]),
             "expected_output": dict(sorted(q["labels"].items(), key=lambda kv: int(kv[0][1:]))),
             "split": splits[q["qid"]], "bucket": "llm_labels", "source": "real", "label_source": SOURCE,
             "unsure": q["unsure"], "restrict_to_export": True} for q in keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows = read_sheet(a.sheet)
    out = build(rows)
    dropped_b = sum(q["qid"] > PART_A_LAST for q in rows)
    dropped_empty = sum(q["qid"] <= PART_A_LAST for q in rows) - len(out)
    counts = {s: sum(e["split"] == s for e in out) for s in ("train", "dev", "test")}
    print(f"{len(rows)} queries read; kept {len(out)} ({counts}); left out {dropped_b} Part B (study-tracker metadata) "
          f"and {dropped_empty} with no relevant visit")
    if a.write:
        with open(OUT, "w", encoding="utf-8") as f:
            for e in out:
                f.write(json.dumps(e) + "\n")
        print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
