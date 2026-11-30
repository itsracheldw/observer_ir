"""Build a hand-labeling sheet: for every query, pool the top visits from several systems for people to judge 0/1.

    python eval/make_label_pool.py                    # top 10 from each available system, all 33 queries
    python eval/make_label_pool.py --depth 15 --systems bm25 observer_sparse observer

Writes results/label_pool_<timestamp>.csv (opens in Excel). Fill the `label` column with 1 (the visit answers the
query) or 0, and `labeler` with your initials. Two people can label copies independently; then run
eval/import_labels.py, which measures agreement, lists disagreements to settle, and writes the final labels.

Pooling (labeling the union of several systems' top results) is the standard way to build relevance labels without
reading every visit for every query; it avoids labels that favour one system. The sheet contains note excerpts,
so it is excluded from git (results/label_pool*).
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import clinical  # noqa: E402
from core.agent import passage  # noqa: E402
from core.data import STRUCTURED as GOLDEN, load_jsonl, load_visits  # noqa: E402
from core.retrieval import SYSTEMS, Searcher  # noqa: E402

GUIDE = ("1 = the visit is a correct answer to the query for this patient at this visit (affirmed, or the context the "
         "query asks for, e.g. a denial for 'denied chest pain'); 0 = not. Judge from the full note in data/Tables if the "
         "excerpt is unclear.")
COLUMNS = ["query_id", "query", "category", "doc_id", "found_by", "best_rank", "structured_label", "mention",
           "diagnosis", "excerpt", "label", "labeler", "notes"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--systems", nargs="+", default=["bm25", "tfidf", "observer_sparse", "observer", "observer_bge", "observer_ce"])
    a = p.parse_args()
    visits = load_visits()
    vmap = {v["doc_id"]: v for v in visits}
    golden = load_jsonl(GOLDEN)
    searchers = {}
    for name in a.systems:
        try:
            searchers[name] = Searcher(visits, SYSTEMS[name])
        except (ImportError, OSError) as e:
            print(f"  skipping {name}: local model unavailable ({e.__class__.__name__})")
    rows = []
    for e in golden:
        pool = {}
        for name, s in searchers.items():
            for rank, r in enumerate(s.search(e["input"], k=a.depth), 1):
                d = pool.setdefault(r["doc_id"], {"found_by": [], "best_rank": rank})
                d["found_by"].append(name)
                d["best_rank"] = min(d["best_rank"], rank)
        for doc in e["expected_output"]:  # also label the structured positives the systems missed
            pool.setdefault(doc, {"found_by": ["structured label only"], "best_rank": ""})
        for doc, info in sorted(pool.items(), key=lambda kv: (kv[1]["best_rank"] == "", kv[1]["best_rank"] or 99)):
            v = vmap[doc]
            ctx = clinical.classify_mentions(v, e["input"])
            rows.append({"query_id": e["id"], "query": e["input"], "category": e["category"], "doc_id": doc,
                         "found_by": "; ".join(info["found_by"]), "best_rank": info["best_rank"],
                         "structured_label": e["expected_output"].get(doc, 0) if e["expected_output"] else "",
                         "mention": ", ".join(f"{k} {n}" for k, n in ctx.items() if n) or "no direct mention",
                         "diagnosis": v["diagnosis"][:200], "excerpt": passage(v, e["input"]), "label": "",
                         "labeler": "", "notes": ""})
    out = ROOT / "results" / f"label_pool_{datetime.now():%Y-%m-%d_%H%M%S}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    n_q = len({r["query_id"] for r in rows})
    print(f"{len(rows)} visit-query pairs to label across {n_q} queries (systems: {', '.join(searchers)})")
    print(f"About {len(rows) * 20 / 3600:.1f} hours per labeler at ~20 s per pair.")
    print(f"Guideline: {GUIDE}")
    print(f"wrote {out.relative_to(ROOT)}  (contains note excerpts: not committed)")


if __name__ == "__main__":
    main()
