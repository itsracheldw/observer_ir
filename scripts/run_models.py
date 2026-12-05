"""Run the retrieval models for one of the two parallel A10 runs (masterplan 3.5). Never loads the labels.

    python scripts/run_models.py --run run1     # cluster 1: S1, S3, S4, S5b, then S2 (each timed alone)
    python scripts/run_models.py --run run2     # cluster 2: S5a (S1, S3, S4 built only for its tie order)
    python scripts/run_models.py --run run1 --first 2 --no-timing   # quick check

A stopped run resumes from its cache: run the same command again.
"""
import sys

import _boot  # noqa: F401

from observer_eval.runner import main_cli

if __name__ == "__main__":
    sys.exit(main_cli())
