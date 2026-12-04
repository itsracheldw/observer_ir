"""Pre-run check: column_overlap (counts only). Builds the passages, then writes results/prechecks/column_overlap.json."""
import json
import sys

import _boot  # noqa: F401

from observer_eval.config import load_config
from observer_eval.infra.cache import atomic_write_json
from observer_eval.prechecks import _out, column_overlap
from observer_eval.runner import Pipeline


def main():
    cfg = load_config()
    pipe = Pipeline(cfg, run_tag="prechecks")
    res = column_overlap(pipe) if "column_overlap" == "token_check" else column_overlap(cfg, pipe)
    atomic_write_json(_out(cfg) / "column_overlap.json", res)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=1, default=str))
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
