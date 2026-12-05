"""Every score, test, table, figure and the deck/report inputs from the merged run files (masterplan 4-5).

    python scripts/make_results.py
"""
import argparse
import sys

import _boot  # noqa: F401

from observer_eval.config import load_config
from observer_eval.infra.guards import InputError
from observer_eval.results import run_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-missing", action="store_true", help="score whichever models have run files")
    a = ap.parse_args()
    try:
        run_results(load_config(), allow_missing=a.allow_missing)
    except InputError as e:
        print(f"STOPPED: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
