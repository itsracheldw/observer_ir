"""Compare two same_copy_counts.json files (Databricks copy vs local copy). Counts only.

    python scripts/prechecks/same_copy_compare.py databricks.json results/prechecks/same_copy_counts.json
"""
import json
import sys

import _boot  # noqa: F401

from observer_eval.prechecks import compare_copies


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
    res = compare_copies(a, b)
    print(json.dumps(res, indent=1))
    return 0 if res["same"] else 1


if __name__ == "__main__":
    sys.exit(main())
