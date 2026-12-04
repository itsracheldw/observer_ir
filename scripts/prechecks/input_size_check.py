"""Pre-run check: input_size_check (counts only). Writes results/prechecks/input_size_check.json."""
import json
import sys

import _boot  # noqa: F401

from observer_eval.config import load_config
from observer_eval.infra.cache import atomic_write_json
from observer_eval.prechecks import _out, input_size_check


def main():
    cfg = load_config()
    res = input_size_check(cfg)
    atomic_write_json(_out(cfg) / "input_size_check.json", res)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=1, default=str))
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
