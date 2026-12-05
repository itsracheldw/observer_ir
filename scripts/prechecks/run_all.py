"""Run every pre-run check whose inputs exist; writes results/prechecks/*.json and summary.md (counts only)."""
import sys

import _boot  # noqa: F401

from observer_eval.config import load_config
from observer_eval.prechecks import run_all


def main():
    res = run_all(load_config())
    bad = [k for k, v in res.items() if v.get("ok") is False]
    print("problems in: " + ", ".join(bad) if bad else "all checks that ran passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
