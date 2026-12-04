"""Pre-run check: label_repeat_agreement (counts only). Writes results/prechecks/label_repeat_agreement.json."""
import json
import sys

import _boot  # noqa: F401

from observer_eval.config import load_config
from observer_eval.infra.cache import atomic_write_json
from observer_eval.prechecks import _out, label_repeat_agreement


def main():
    cfg = load_config()
    res = label_repeat_agreement(cfg)
    atomic_write_json(_out(cfg) / "label_repeat_agreement.json", res)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=1, default=str))
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
