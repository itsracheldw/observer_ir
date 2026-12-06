"""Privacy check before every commit (masterplan 5.5). Blocks a commit if a staged file:
  - lies under a data folder that is never committed (tables, transcripts, dictionary, label repeat/usage files,
    model files, run files and caches);
  - is a CSV/JSON under results/ or docs/ holding a run of more than 20 consecutive words (looks like record text);
  - shares any 10-word run with the local notes or transcripts (only when the data are present on this machine).
Prints file names and counts only, never text.

    python scripts/check_no_notes.py            # the staged files
    python scripts/check_no_notes.py FILE ...   # these files
"""
from __future__ import annotations

import csv
import io
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCKED = ["data/Tables/", "data/Transcripts/", "data/dictionary/", "models_cache/", "results/runs/",
           "results/cache/", "results_fixtures/", "data/labels/query_visit_labels.csv", "data/labels/query_visit_labels_repeat.csv",
           "results/errors/missed_visits.csv",
           "data/labels/llm_label_usage.json", "data/labels/llm_label_usage_repeat.json"]
ALLOWED = {"README.md", ".gitkeep"}
WORDS = re.compile(r"[A-Za-z][A-Za-z'\-]*")


def staged() -> list[str]:
    out = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"], capture_output=True,
                         text=True, cwd=ROOT)
    return [p for p in out.stdout.splitlines() if p.strip()]


def longest_word_run(text: str) -> int:
    """Longest run of consecutive word-like tokens (punctuation at the edges allowed)."""
    best = cur = 0
    for tok in str(text).split():
        if WORDS.fullmatch(tok.strip(".,;:!?()\"'")):
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def strings_in(path: Path):
    text = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix == ".json":
        try:
            data = json.loads(text)
        except ValueError:
            yield text
            return
        stack = [data]
        while stack:
            x = stack.pop()
            if isinstance(x, dict):
                stack.extend(x.values())
                stack.extend(k for k in x.keys() if isinstance(k, str))
            elif isinstance(x, list):
                stack.extend(x)
            elif isinstance(x, str):
                yield x
    else:
        for row in csv.reader(io.StringIO(text)):
            yield from row


def shingles(text: str, n: int = 10) -> set:
    w = [x.lower() for x in WORDS.findall(text)]
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def record_shingles() -> set:
    out = set()
    note = ROOT / "data" / "Tables" / "note.csv"
    if note.exists():
        with open(note, encoding="utf-8-sig", errors="ignore") as fh:
            for row in csv.DictReader(fh):
                out |= shingles(row.get("note_text", ""))
    tdir = ROOT / "data" / "Transcripts"
    for f in tdir.glob("*.csv") if tdir.exists() else []:
        with open(f, encoding="utf-8-sig", errors="ignore") as fh:
            for row in csv.DictReader(fh):
                out |= shingles(row.get("Transcript", ""))
    return out


def main(argv) -> int:
    files = argv or staged()
    if not files:
        print("nothing staged")
        return 0
    problems = []
    for f in files:
        p = f.replace("\\", "/")
        if any(p.startswith(b) or p == b.rstrip("/") for b in BLOCKED) and Path(p).name not in ALLOWED:
            problems.append(f"{p}: data/run files are never committed")
    texty = [f for f in files if Path(f).suffix in (".csv", ".json") and
             (f.startswith("results/") or f.startswith("docs/")) and (ROOT / f).exists()]
    for f in texty:
        run = max((longest_word_run(s) for s in strings_in(ROOT / f)), default=0)
        if run > 20:
            problems.append(f"{f}: holds a run of {run} consecutive words (looks like record text)")
    rec = record_shingles()
    if rec:
        for f in files:
            fp = ROOT / f
            if fp.exists() and fp.suffix in (".md", ".csv", ".json", ".txt", ".py", ".yaml") and \
                    not f.startswith("data/"):
                hits = len(shingles(fp.read_text(encoding="utf-8", errors="ignore")) & rec)
                if hits:
                    problems.append(f"{f}: shares {hits} ten-word runs with the notes or transcripts")
    if problems:
        print("BLOCKED:\n  " + "\n  ".join(problems))
        return 1
    print(f"{len(files)} file(s) checked: OK" + ("" if rec else " (no local record files to compare against)"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
