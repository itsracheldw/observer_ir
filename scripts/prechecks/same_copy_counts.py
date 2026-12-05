"""Pre-run check: same_copy_counts (counts only). Writes results/prechecks/same_copy_counts.json."""
import json
import sys

import _boot  # noqa: F401

from observer_eval.config import load_config
from observer_eval.infra.cache import atomic_write_json
from observer_eval.prechecks import _out, same_copy_counts


def main():
    cfg = load_config()
    res = same_copy_counts(cfg)
    atomic_write_json(_out(cfg) / "same_copy_counts.json", res)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=1, default=str))
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
