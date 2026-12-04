"""Run manifest: git commit, model revisions, vocabulary versions, Python version, device, seeds, input files
and their SHA-256 (a fingerprint reveals nothing about the content)."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

from observer_eval.runner import git_commit


def sha256_file(path: Path) -> str | None:
    path = Path(path)
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data_fingerprint(cfg) -> str | None:
    """SHA-256 over the used tables and the transcripts (names and bytes), in a fixed order."""
    h = hashlib.sha256()
    files = [Path(cfg.paths.tables_dir) / f"{t}.csv" for t in cfg.tables.used]
    tdir = Path(cfg.paths.transcripts_dir)
    if tdir.is_dir():
        files += sorted(p for p in tdir.iterdir() if p.suffix.lower() in (".csv", ".xlsx"))
    if not all(f.exists() for f in files[: len(cfg.tables.used)]):
        return None
    for f in files:
        h.update(f.name.encode())
        h.update((sha256_file(f) or "").encode())
    return h.hexdigest()


def build_manifest(cfg, merged: dict | None) -> dict:
    vers = Path(cfg.paths.vocab_dir) / "VERSIONS.json"
    return {
        "git_commit": git_commit(), "python": platform.python_version(),
        "seed": int(cfg.seed), "fake_models": bool(cfg.models.fake),
        "model_revisions": (merged or {}).get("run1", {}).get("model_revisions"),
        "devices": {k: (merged or {}).get(k, {}).get("device") for k in ("run1", "run2")},
        "vocab_versions": json.loads(vers.read_text()) if vers.exists() else None,
        "inputs": {"queries_sha256": sha256_file(cfg.paths.queries), "labels_sha256": sha256_file(cfg.paths.labels),
                   "red_team_sha256": sha256_file(cfg.paths.red_team),
                   "requirements_lock_sha256": sha256_file(Path(__file__).resolve().parents[3] / "requirements.lock")},
        "data_fingerprint": data_fingerprint(cfg),
        "settings": {"ce_top_visits": int(cfg.ce_top_visits), "passage_words": int(cfg.passages.words),
                     "passage_overlap": int(cfg.passages.overlap), "token_limit": int(cfg.passages.token_limit),
                     "bootstrap": int(cfg.evaluation.bootstrap), "permutations": int(cfg.evaluation.permutations),
                     "random_shuffles": int(cfg.evaluation.random_shuffles)},
    }
