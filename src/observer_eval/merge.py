"""Merge the two parallel runs (masterplan 3.5) into results/runs/main/: S1-S4 and S5b from run 1, S5a from
run 2, with their red-team and demographic run files and timings. Refuses runs from different commits or
passages, a run made with fake models next to a real one, or a partial (--first) run."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from observer_eval.infra.cache import atomic_write_json


class MergeError(RuntimeError):
    pass


def _done(folder: Path, tag: str) -> dict:
    p = folder / f"{tag}_done.json"
    if not p.exists():
        raise MergeError(f"{tag} has not finished: {p} not found")
    return json.loads(p.read_text(encoding="utf-8"))


def merge(cfg, allow_partial: bool = False) -> dict:
    root = Path(cfg.paths.results_root) / "runs"
    d1, d2 = _done(root / "run1", "run1"), _done(root / "run2", "run2")
    problems = []
    if d1["git_commit"] != d2["git_commit"]:
        problems.append(f"different git commits ({d1['git_commit'][:10]} vs {d2['git_commit'][:10]})")
    i1, i2 = d1.get("inputs") or {}, d2.get("inputs") or {}
    for k in ("queries", "red_team"):
        if i1.get(k) != i2.get(k):
            problems.append(f"the two runs read different {k} files (SHA-256 {str(i1.get(k))[:10]} vs "
                            f"{str(i2.get(k))[:10]}): copy the repo's data/ files to both with make layout")
    if d1["passages_key"] != d2["passages_key"]:
        problems.append("different passages (the data or settings differ between the clusters)")
    if d1["fake_models"] != d2["fake_models"]:
        problems.append("one run used fake models")
    if not allow_partial and (d1.get("first") or d2.get("first")):
        problems.append("a run was limited to the first N queries (--first)")
    if d1.get("ce_top_visits") != d2.get("ce_top_visits"):
        problems.append("different ce_top_visits settings")
    if problems:
        raise MergeError("runs can't be merged: " + "; ".join(problems))
    out = root / "main"
    if out.exists():
        shutil.rmtree(out)
    (out / "timing").mkdir(parents=True)
    copied = {}
    for tag, done in (("run1", d1), ("run2", d2)):
        src = root / tag
        for m in done["models"]:
            shutil.copy2(src / f"{m}.trec", out / f"{m}.trec")
            t = src / "timing" / f"{m}.csv"
            if t.exists():
                shutil.copy2(t, out / "timing" / f"{m}.csv")
            copied[m] = tag
            for sub in ("redteam", "nodemo"):
                f = src / sub / f"{m}.trec"
                if f.exists():
                    (out / sub).mkdir(exist_ok=True)
                    shutil.copy2(f, out / sub / f"{m}.trec")
        for sub in ("redteam", "nodemo"):
            sk = src / sub / "skipped.json"
            if sk.exists():
                merged_p = out / sub / "skipped.json"
                merged = json.loads(merged_p.read_text()) if merged_p.exists() else {}
                merged.update({m: v for m, v in json.loads(sk.read_text()).items() if m in done["models"]})
                atomic_write_json(merged_p, merged)
            vj = src / sub / "variant.json"
            if vj.exists():
                shutil.copy2(vj, out / sub / f"variant_{tag}.json")
    for f in ("context_counts.json", "passages.json"):
        if (root / "run1" / f).exists():
            shutil.copy2(root / "run1" / f, out / f)
    info = {"from": copied, "run1": d1, "run2": d2, "fake_models": d1["fake_models"]}
    atomic_write_json(out / "merged.json", info)
    return info
