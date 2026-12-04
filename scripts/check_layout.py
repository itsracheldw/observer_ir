"""Check that every input file is where the config expects it, on this machine (counts and paths only).

    python scripts/check_layout.py                    # report what is present / missing
    python scripts/check_layout.py --copy-from-repo   # also copy the committed inputs (queries, red team, labels,
                                                      # vocab) from the repo's data/ into DATA_ROOT

When DATA_ROOT points somewhere other than the repo's data/ folder (e.g. a Databricks volume), every path in
config/config.yaml moves with it: the query, red-team, label and vocabulary files must be there too, not only the
tables. --copy-from-repo copies the committed ones over; it never copies tables, transcripts or the dictionary.
Exit code 0 when everything needed for the model runs is present, 1 otherwise.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import _boot  # noqa: F401

from observer_eval.config import REPO, load_config

COMMITTED = ["queries", "red_team", "labels", "vocab_dir"]          # copied by --copy-from-repo
NEEDED_FOR_RUNS = ["tables_dir", "transcripts_dir", "dictionary", "queries", "red_team", "vocab_dir"]
NEEDED_FOR_RESULTS = ["labels"]
OPTIONAL = ["labels_repeat", "usage", "usage_repeat"]


def describe(p: Path) -> str:
    if not p.exists():
        return "MISSING"
    if p.is_dir():
        return f"ok ({sum(1 for _ in p.iterdir())} entries)"
    return f"ok ({p.stat().st_size} bytes)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy-from-repo", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    paths = cfg.paths
    repo_cfg = load_config(overrides={"paths": {"data_root": str(REPO / "data")}})
    if a.copy_from_repo:
        for key in COMMITTED:
            src, dst = Path(repo_cfg.paths[key]), Path(paths[key])
            if not src.exists() or src.resolve() == dst.resolve():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
            print(f"copied {key}: repo data/ -> {dst}")
    print(f"data_root: {paths.data_root}\nresults_root: {paths.results_root}\nmodels_cache: {paths.models_cache}")
    bad = []
    for group, keys in (("needed for the model runs", NEEDED_FOR_RUNS),
                        ("needed for make results", NEEDED_FOR_RESULTS), ("optional", OPTIONAL)):
        print(f"\n{group}:")
        for k in keys:
            p = Path(paths[k])
            state = describe(p)
            print(f"  {k:16s} {state:22s} {p}")
            if state == "MISSING" and group != "optional":
                bad.append(k)
    tdir = Path(paths.tables_dir)
    if tdir.exists():
        have = {f.stem for f in tdir.glob("*.csv")}
        missing = [t for t in cfg.tables.used if t not in have]
        print(f"\ntables: {len(have)} CSVs; missing used tables: {missing or 'none'}")
        bad += [f"table {t}" for t in missing]
    trd = Path(paths.transcripts_dir)
    if trd.exists():
        n = len([f for f in trd.iterdir() if f.suffix.lower() in (".csv", ".xlsx")])
        print(f"transcripts: {n} files (expected {cfg.expected.n_visits})")
    vd = Path(paths.vocab_dir)
    for f in ("rxnorm.json", "abbreviations.json", "hpo.json", "stopwords_english.txt"):
        if not (vd / f).exists():
            bad.append(f"vocab {f}")
            print(f"vocab: {f} MISSING (run make vocab, commit data/vocab/, then --copy-from-repo)")
    lock = REPO / "config" / "models_lock.json"
    print(f"model lock: {'ok' if lock.exists() else 'MISSING (run make models)'}")
    if not lock.exists():
        bad.append("models_lock.json")
    print("\nREADY" if not bad else f"\nNOT READY: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
