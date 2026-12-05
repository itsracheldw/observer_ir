"""make_results, scoring only the visits the label file judges. For runs whose corpus held more visits than the
labeler judged (the export's visit_occurrence had 226 visits; the labels cover the 104 with a transcript).

    python scripts/results_on_labeled.py

Each model's ranking keeps its order with the unlabeled visits dropped, then the normal results step runs and
writes the usual results folder. This is a deviation from the masterplan (log it in section 8): BM25 statistics and
S4's fused ranks were computed over all visits, and S5b's top-20 re-ranking included unlabeled visits.
"""
import os
import subprocess
import sys

import _boot  # noqa: F401

import observer_eval.results as R
from observer_eval.config import load_config
from observer_eval.io.labels import load_labels
from observer_eval.io.queries import load_queries


def main() -> int:
    cfg = load_config()
    labels = load_labels(cfg, load_queries(cfg))
    judged = set().union(*(set(v) for v in labels.values()))
    print(f"label file judges {len(judged)} visits (IDs {min(judged)}-{max(judged)}); scoring those only")
    original = R._read_runs

    def read_judged(folder, models):
        runs = original(folder, models)
        return {m: {q: [(v, s) for v, s in rows if v in judged] for q, rows in r.items()} for m, r in runs.items()}
    R._read_runs = read_judged
    R.run_results(cfg)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return subprocess.run([sys.executable, os.path.join(root, "scripts", "check_outputs.py")]).returncode


if __name__ == "__main__":
    sys.exit(main())
