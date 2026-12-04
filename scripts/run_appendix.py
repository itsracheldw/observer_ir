"""Appendix models S2a, S2b and S4b (masterplan 3.3); the supervised re-ranker runs inside make_results (it needs
the labels). Writes results/runs/appendix/main/.

    python scripts/run_appendix.py
"""
import argparse
import sys

import _boot  # noqa: F401

from observer_eval.config import load_config
from observer_eval.runner import Pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int)
    a = ap.parse_args()
    cfg = load_config()
    Pipeline(cfg, run_tag="appendix").run_variant("main", models=list(cfg.runs.appendix_models), first=a.first)
    return 0


if __name__ == "__main__":
    sys.exit(main())
