"""Preview run 1's scores (S1-S4, S5b) before run 2 finishes. Writes a full results set for those five models to
<RESULTS_ROOT>/preview/ (deck inputs, figures, tests C1-C4 and C5b); the final merge and results are untouched.

    python scripts/preview_run1.py

The preview is for a look only: S5a is missing, so C5a, the rank probabilities and the recommendation are partial,
and Holm's correction runs over five tests instead of six. Every file says PREVIEW in results/preview/deck.
Run `merge` and `results` after both runs for the numbers that go in the deck.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import _boot  # noqa: F401

from observer_eval.config import load_config


def main() -> int:
    cfg = load_config()
    root = Path(cfg.paths.results_root)
    run1 = root / "runs" / "run1"
    done = run1 / "run1_done.json"
    if not done.exists():
        print(f"run 1 has not finished: {done} not found")
        return 1
    prev = root / "preview"
    if prev.exists():
        shutil.rmtree(prev)
    main_dir = prev / "runs" / "main"
    main_dir.mkdir(parents=True)
    for f in run1.glob("*.trec"):
        shutil.copy2(f, main_dir / f.name)
    for sub in ("timing", "redteam", "nodemo"):
        if (run1 / sub).exists():
            shutil.copytree(run1 / sub, main_dir / sub)
    for name in ("context_counts.json", "passages.json"):
        if (run1 / name).exists():
            shutil.copy2(run1 / name, main_dir / name)
    if (root / "prechecks").exists():
        shutil.copytree(root / "prechecks", prev / "prechecks")
    d = json.loads(done.read_text())
    (main_dir / "merged.json").write_text(json.dumps({"fake_models": d.get("fake_models"),
                                                      "git_commit": d.get("git_commit"), "preview": "run1 only"}))
    os.environ["RESULTS_ROOT"] = str(prev)
    from observer_eval.results import run_results
    run_results(load_config(), allow_missing=True)
    deck = prev / "deck" / "deck_inputs.md"
    deck.write_text("> **PREVIEW: run 1 only (S1-S4, S5b). S5a, C5a and the recommendation are missing; Holm over 5 "
                    "tests. Not for the deck.**\n\n" + deck.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"\npreview written to {prev}; open {deck}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
