"""Dynamic result count: how many visits to return, chosen by a score threshold instead of a fixed k.

    python eval/dynamic_k.py                       # sweep thresholds for observer_sparse on dev queries
    python eval/dynamic_k.py --system observer --split test

A result is kept when its score is at least min_rel x the top score (capped at --max results). For each threshold
we report how many visits come back on average and the precision / recall / F1 of that returned set against the
labels. Ranking metrics (nDCG) don't change with a cutoff, so set metrics are the ones to compare. Choose the
threshold on dev queries only; the agent uses it to decide how many visits to show (core/agent.py MIN_REL).
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.data import load_jsonl, load_visits  # noqa: E402
from core.retrieval import SYSTEMS, Searcher  # noqa: E402

THRESHOLDS = [None, 0.5, 0.65, 0.8, 0.85, 0.9, 0.95]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--system", default="observer_ltr", choices=list(SYSTEMS))
    p.add_argument("--split", default="dev", choices=["train", "dev", "test", "all"])
    p.add_argument("--max", type=int, default=10)
    a = p.parse_args()
    visits = load_visits()
    examples = [e for e in load_jsonl() if e["expected_output"] and (a.split == "all" or e["split"] == a.split)]
    s = Searcher(visits, SYSTEMS[a.system])
    runs = {e["id"]: s.search(e["input"], k=50) for e in examples}
    lines = [f"# Dynamic result count ({a.system}, {a.split} queries, max {a.max}), {datetime.now():%Y-%m-%d %H:%M}\n",
             "| min_rel | avg returned | precision | recall | F1 |", "|---|---|---|---|---|"]
    best = None
    for t in THRESHOLDS:
        n, P, R, F = [], [], [], []
        for e in examples:
            res = runs[e["id"]]
            if t and res and res[0]["score"] > 0:
                res = [r for r in res if r["score"] >= t * res[0]["score"]]
            got = [r["doc_id"] for r in res[: a.max]]
            rel = {d for d, g in e["expected_output"].items() if g}
            hit = len(set(got) & rel)
            p_, r_ = (hit / len(got) if got else 0.0), (hit / len(rel) if rel else 0.0)
            n.append(len(got)), P.append(p_), R.append(r_), F.append(2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0)
        row = [sum(x) / len(x) for x in (n, P, R, F)]
        label = "fixed k" if t is None else f"{t:.2f}"
        lines.append(f"| {label} | {row[0]:.1f} | {row[1]:.3f} | {row[2]:.3f} | {row[3]:.3f} |")
        if best is None or row[3] > best[1]:
            best = (label, row[3])
    lines.append(f"\nBest F1 on {a.split}: min_rel = {best[0]} (F1 {best[1]:.3f}).")
    print("\n".join(lines))
    out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_dynamic_k.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
