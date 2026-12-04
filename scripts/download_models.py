"""Download Qwen3-Embedding-0.6B and the MedCPT cross-encoder into models_cache/ at pinned revisions, so runs
never need internet, and record each revision (Hugging Face commit hash) in config/models_lock.json.

    python scripts/download_models.py            # first time: pins the current revision of each model
    python scripts/download_models.py --check    # verifies the lock and the files

If config/models_lock.json already names a revision, that exact revision is downloaded. Commit the lock file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _boot  # noqa: F401

from observer_eval.config import load_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    lock_p = Path(cfg.paths.models_lock)
    lock = json.loads(lock_p.read_text()) if lock_p.exists() else {}
    cache = Path(cfg.paths.models_cache)
    names = [cfg.models.dense.name, cfg.models.cross.name]
    if a.check:
        bad = [n for n in names if n not in lock or not (cache / lock[n]["path"]).exists()]
        print("models ok" if not bad else f"missing: {bad}")
        return 1 if bad else 0
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    for name in names:
        rev = lock.get(name, {}).get("revision") or api.model_info(name).sha
        folder = f"{name.replace('/', '__')}__{rev[:12]}"
        snapshot_download(repo_id=name, revision=rev, local_dir=str(cache / folder))
        lock[name] = {"revision": rev, "path": folder}
        print(f"{name}: revision {rev[:12]} in {cache / folder}")
    lock_p.write_text(json.dumps(lock, indent=1))
    print(f"lock written: {lock_p} (commit it)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
