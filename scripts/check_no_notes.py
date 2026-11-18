"""Privacy check before a commit: no records, no note text, nothing that must stay local.

    python scripts/check_no_notes.py            # checks the files staged with `git add`
    python scripts/check_no_notes.py FILE ...   # checks these files instead

Fails (exit code 1) when a file to commit
  - is a data or record file: anything under data/Tables, any .xlsx / .xls spreadsheet, *_per_example.csv,
    *_failures.csv, label_pool*, label_disagreements*, results/silver/, logs/
  - contains 10 or more words in a row copied from a clinic note (data/Tables/note.csv) or a visit transcript
    (data/Tables/transcripts/*.xlsx or *.csv)
Warns (does not fail) about files that are normally regenerated and not committed: models/ltr.json,
results/history.csv.
Prints file names and counts only, never the matching text.
"""
import csv
import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTES = ROOT / "data" / "Tables" / "note.csv"
N = 10  # words in a row that count as copied note text
BLOCKED = [r"^data/Tables/", r"_per_example\.csv$", r"_failures\.csv$", r"(^|/)label_pool", r"(^|/)label_disagreements",
           r"^results/silver/", r"^logs/", r"\.parquet$", r"\.xlsx?$"]  # spreadsheets: transcripts or exports
WARN = {"models/ltr.json": "the trained re-ranker; commit only if it was retrained on purpose",
        "results/history.csv": "appended by every harness run; normally not committed"}


def words(text):
    return re.findall(r"[a-z0-9]+", html.unescape(text).lower())


def note_shingles():
    """Every run of N words from the notes and transcripts, as a set of tuples. Empty if they are not on this machine."""
    csv.field_size_limit(10 ** 9)
    out = set()

    def add(text):
        w = words(text or "")
        out.update(tuple(w[i:i + N]) for i in range(len(w) - N + 1))

    if NOTES.exists():
        with open(NOTES, newline="", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                add(row.get("note_text"))
    sys.path.insert(0, str(ROOT))
    from core.data import read_transcript, transcript_files
    for path in transcript_files(NOTES.parent)[0].values():
        text = read_transcript(path)["text"]  # always checked, even when OBSERVER_TRANSCRIPTS=off
        add(text)
        add(re.sub(r"(?m)^[^:\n]{1,40}: ", "", text))  # the same dialogue quoted without "Doctor:" / "Patient:"
    return out


def staged():
    r = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"], cwd=ROOT,
                       capture_output=True, text=True)
    return [ln for ln in r.stdout.splitlines() if ln]


def main():
    files = [Path(f).as_posix() for f in sys.argv[1:]] or staged()
    if not files:
        print("Nothing staged. Stage the files first (git add ...), or pass file names.")
        return 0
    problems = 0
    shingles = note_shingles()
    if not shingles:
        print("note: no notes or transcripts found in data/Tables, so the copied-text check is skipped; the file-name "
              "checks still run.")
    for f in files:
        if any(re.search(p, f) for p in BLOCKED):
            print(f"  BLOCKED  {f}: data or record file; it must never be committed")
            problems += 1
            continue
        if f in WARN:
            print(f"  warning  {f}: {WARN[f]}")
        path = ROOT / f
        if not shingles or not path.is_file() or path.stat().st_size > 20_000_000:
            continue
        try:
            w = words(path.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
        hits = sum(1 for i in range(len(w) - N + 1) if tuple(w[i:i + N]) in shingles)
        if hits:
            print(f"  BLOCKED  {f}: {hits} run(s) of {N}+ words copied from clinic notes or transcripts")
            problems += 1
    print(f"\n{len(files)} file(s) checked: " + ("OK, safe to commit." if not problems else
          f"{problems} problem(s). Unstage with: git restore --staged <file>"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
