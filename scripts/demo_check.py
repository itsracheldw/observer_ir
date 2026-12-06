"""Pre-demo check for running the search app on a laptop (e.g. a Mac with Apple silicon). Counts and paths only.

    python scripts/demo_check.py                 # versions, device, input files, then one test search per model
    python scripts/demo_check.py --models S1,S4  # test only these models

Prints READY or what to fix. It never prints record text: only visit counts and timings.
"""
import argparse
import platform
import sys
import time
import traceback
from pathlib import Path

import _boot  # noqa: F401

from observer_eval.config import load_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="S1,S3,S4,S5b,S2")
    a = ap.parse_args()
    problems = []
    print(f"python {platform.python_version()} on {platform.system()} {platform.machine()}")
    try:
        import sentence_transformers
        import torch
        import transformers
        print(f"torch {torch.__version__} · transformers {transformers.__version__} · "
              f"sentence-transformers {sentence_transformers.__version__}")
        import transformers.modeling_utils  # noqa: F401  (surfaces the real error behind 'could not import PreTrainedModel')
    except Exception as e:
        problems.append(f"libraries: {type(e).__name__}: {e} (run `make setup` in a fresh .venv)")
    from observer_eval.infra.device import device_label, pick_device
    cfg = load_config()
    print("device:", device_label(pick_device(cfg.runs.device)))
    paths = cfg.paths
    tables = Path(paths.tables_dir)
    n_tables = len(list(tables.glob("*.csv"))) if tables.exists() else 0
    n_tx = len([f for f in Path(paths.transcripts_dir).glob("*") if f.is_file() and f.suffix != ".md"]) \
        if Path(paths.transcripts_dir).exists() else 0
    checks = [("tables", n_tables >= 12, f"{n_tables} CSVs in {tables}"),
              ("transcripts", n_tx >= cfg.expected.n_visits, f"{n_tx} files in {paths.transcripts_dir}"),
              ("dictionary", Path(paths.dictionary).exists(), str(paths.dictionary)),
              ]
    from observer_eval.retrieval.neural import model_entry
    for label, name in (("Qwen3 weights", cfg.models.dense.name), ("MedCPT weights", cfg.models.cross.name)):
        try:
            checks.append((label, True, str(model_entry(cfg, name)["path"])))
        except Exception as e:
            checks.append((label, False, str(e)))
    cache = Path(paths.cache_dir)
    has_cache = cache.exists() and any(cache.rglob("*"))
    for name, ok, where in checks:
        print(f"  {name:12s} {'ok' if ok else 'MISSING':8s} {where}")
        if not ok:
            problems.append(f"{name} missing: {where}")
    print(f"  {'S3 cache':12s} {'ok' if has_cache else 'none':8s} {cache}"
          + ("" if has_cache else "  (S3/S4 will embed every passage once: minutes on a Mac GPU)"))
    if problems:
        print("\nNOT READY:\n  " + "\n  ".join(problems))
        return 1
    from observer_eval.app.engine import Engine
    t = time.time()
    engine = Engine(cfg)
    print(f"\ncorpus loaded in {time.time() - t:.0f} s: {engine.health()['visits']} visits, "
          f"{engine.health()['passages']} passages; fake models: {engine.health()['fake_models']}")
    failed = []
    for m in [x.strip() for x in a.models.split(",") if x.strip()]:
        t = time.time()
        try:
            r = engine.search("chest pain", model=m)
            t1 = time.time() - t
            t = time.time()
            engine.search("shortness of breath", model=m)
            print(f"  {m:4s} ok   first search {t1:6.1f} s · next {time.time() - t:5.2f} s · {r['n_visits']} visits ranked")
        except Exception:
            failed.append(m)
            print(f"  {m:4s} FAILED")
            traceback.print_exc(limit=6)
    print("\nREADY" if not failed else f"\nNOT READY: {failed} failed (error above)")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
