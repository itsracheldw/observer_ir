"""Score one red-team control query with S5a and S5b (label file not loaded) and project the full runs' GPU time
against the budget (config runs.gpu_budget_hours, 40). Run on an A10 before tagging.

    python scripts/smoke_test.py
"""
import sys
import time

import _boot  # noqa: F401

from observer_eval.config import load_config
from observer_eval.io.queries import load_queries, load_red_team
from observer_eval.runner import Pipeline


def main():
    cfg = load_config()
    rt = load_red_team(cfg)
    ctrl = next((q for q in rt if q.category == "control"), None)
    if ctrl is None:
        print("no red-team query of category 'control' found")
        return 1
    n_main = len(load_queries(cfg))
    skip = {m: set(v) for m, v in cfg.red_team.skip_categories.items()}
    n_rt = {m: sum(1 for q in rt if q.category not in skip.get(m, set())) for m in ("S5a", "S5b")}
    t0 = time.perf_counter()
    pipe = Pipeline(cfg, run_tag="smoke")
    setup = time.perf_counter() - t0
    res, secs, _ = pipe.rank_queries(["S5a", "S5b"], [(ctrl.query_id, ctrl.text, ctrl.category)], progress_every=0)
    s1 = secs["S1"][ctrl.query_id] + secs["S3"][ctrl.query_id]
    a, b = secs["S5a"][ctrl.query_id], secs["S5b"][ctrl.query_id]
    setup += sum(pipe._setup.values())        # index building, model loads, embedding every passage: once per run
    run1 = setup + n_main * (b + s1 * 3) + n_rt["S5b"] * b
    run1_demo = 0.15 * run1
    run2 = setup + n_main * a + n_rt["S5a"] * a + 0.05 * n_main * a
    total = run1 + run1_demo + run2
    budget = float(cfg.runs.gpu_budget_hours)
    print(f"device: {pipe.device_label}; passages: {len(pipe.passages)}; one query: S5a {a:.1f} s, S5b {b:.1f} s; "
          f"one-time setup {setup / 60:.1f} min (counted once per run)")
    print(f"projected run 1 (S1-S4, S5b, red team, demographic): {(run1 + run1_demo) / 3600:.1f} h")
    print(f"projected run 2 (S5a, red team, demographic):        {run2 / 3600:.1f} h")
    print(f"projected GPU hours, both clusters: {total / 3600:.1f} h of a {budget:.0f} h budget")
    if total / 3600 > budget:
        print("WARNING: over the GPU budget. Do not start the full runs; see docs/RUNBOOK.md (budget section).")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
