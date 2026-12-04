"""Pre-run check: check_labels (counts only). Writes results/prechecks/check_labels.json."""
import json
import sys

import _boot  # noqa: F401

from observer_eval.config import load_config
from observer_eval.infra.cache import atomic_write_json
from observer_eval.prechecks import _out, check_labels


def main():
    cfg = load_config()
    res = check_labels(cfg)
    atomic_write_json(_out(cfg) / "check_labels.json", res)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=1, default=str))
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
