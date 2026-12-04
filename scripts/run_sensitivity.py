"""Optional settings and corpus runs (masterplan 4.4), never adopted as the main setting. Each writes
results/runs/sensitivity/<variant>/. Default models: S1-S4 and S5b; S5a only with --with-s5a (full-depth
MedCPT for every passage: several GPU hours per variant). p512 never runs S5a/S5b (passages exceed 512 tokens).

    python scripts/run_sensitivity.py --variants p128 repeat_structured no_affect p512 --bm25-grid
"""
import argparse
import itertools
import sys

import _boot  # noqa: F401

from observer_eval.config import load_config
from observer_eval.runner import Pipeline

VARIANTS = ["p128", "p512", "repeat_structured", "no_affect"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--with-s5a", action="store_true")
    ap.add_argument("--bm25-grid", action="store_true", help="S1 with k1 in {0.9, 1.2, 1.5} x b in {0.4, 0.75}")
    ap.add_argument("--first", type=int)
    a = ap.parse_args()
    for v in a.variants:
        models = ["S1", "S2", "S3", "S4"] + ([] if v == "p512" else ["S5b"] + (["S5a"] if a.with_s5a else []))
        Pipeline(load_config(), run_tag="sensitivity", variant=v).run_variant(v, models=models, first=a.first)
    if a.bm25_grid:
        for k1, b in itertools.product([0.9, 1.2, 1.5], [0.4, 0.75]):
            cfg = load_config(overrides={"bm25": {"k1": k1, "b": b}})
            Pipeline(cfg, run_tag="sensitivity").run_variant(f"bm25_k1_{k1}_b_{b}", models=["S1"], first=a.first)
    return 0


if __name__ == "__main__":
    sys.exit(main())
