"""Demographic check (masterplan 4.6): the run's own main models again, with the demographic fields left out of the
visit text. Cross-encoders rescore only the passages that changed (cache).

    python scripts/run_demographic.py --run run1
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
    p = Pipeline(load_config(), a.run, variant="demographic")
    p.run_variant("nodemo", first=a.first)
    print(f"columns left out: {p.builder.report.dropped_columns}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
