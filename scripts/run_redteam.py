"""Red-team queries through the run's own main models (masterplan 4.6); S5a/S5b skip the very_long category.

    python scripts/run_redteam.py --run run1
"""
import argparse
import sys

import _boot  # noqa: F401

from observer_eval.config import load_config
from observer_eval.runner import Pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["run1", "run2"], required=True)
    ap.add_argument("--first", type=int)
    a = ap.parse_args()
    Pipeline(load_config(), a.run).run_redteam(first=a.first)
    return 0


if __name__ == "__main__":
    sys.exit(main())
