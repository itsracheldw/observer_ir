"""Check that a run wrote every output listed in docs/OUTPUTS.md (src/observer_eval/report/outputs_list.py).

    python scripts/check_outputs.py               # exit 1 if a required file is missing
    python scripts/check_outputs.py --write-doc   # regenerate docs/OUTPUTS.md from the list
"""
import argparse
import sys
from pathlib import Path

import _boot  # noqa: F401

from observer_eval.config import load_config
from observer_eval.report.outputs_list import OUTPUTS

ROOT = Path(__file__).resolve().parents[1]


def write_doc():
    lines = ["# Outputs", "", "Every file a full run writes under `results/` (generated from "
             "`src/observer_eval/report/outputs_list.py`). Every number in the deck and the report is read from "
             "these files; `deck/deck_inputs.md` gathers them by slide and report section.", "",
             "Files hold visit IDs, topic IDs and numbers only. `results/runs/` and `results/cache/` are never "
             "committed.", "", "| File | Holds | Used in |", "|---|---|---|"]
    lines += [f"| `results/{p}` | {what} | {used} |" for p, _, what, used in OUTPUTS]
    (ROOT / "docs" / "OUTPUTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("docs/OUTPUTS.md written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-doc", action="store_true")
    a = ap.parse_args()
    if a.write_doc:
        write_doc()
        return 0
    root = Path(load_config().paths.results_root)
    missing = [p for p, req, _, _ in OUTPUTS if req and not (root / p).exists()]
    if missing:
        print(f"{len(missing)} outputs missing:\n  " + "\n  ".join(missing))
        return 1
    print(f"all {len(OUTPUTS)} outputs present in {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
