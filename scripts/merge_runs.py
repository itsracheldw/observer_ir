"""After both runs have finished: check they used the same commit and passages, then copy their run files and
timings into results/runs/main/ (S1-S4 and S5b from run 1, S5a from run 2).

    python scripts/merge_runs.py
"""
import argparse
import sys

import _boot  # noqa: F401

from observer_eval.config import load_config
from observer_eval.merge import MergeError, merge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true", help="accept --first runs (testing only)")
    a = ap.parse_args()
    try:
        info = merge(load_config(), allow_partial=a.allow_partial)
    except MergeError as e:
        print(f"MERGE REFUSED: {e}")
        return 1
    print(f"merged: {info['from']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
