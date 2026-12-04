"""Privacy check before a commit: no records, no note text, nothing that must stay local.

    python scripts/check_no_notes.py            # checks the files staged with `git add`
    python scripts/check_no_notes.py FILE ...   # checks these files instead

Fails (exit code 1) when a file to commit
  - is a data or record file: anything under data/Tables or data/Transcripts (except .gitkeep), any .xlsx / .xls
    spreadsheet, any notebook (.ipynb), run files under results/runs/, logs/
  - contains 10 or more words in a row copied from a clinic note (data/Tables/note.csv), a visit transcript
    (data/Transcripts/*.csv) or an open-ended survey answer
Prints file names and counts only, never the matching text.
"""
import csv
import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "data" / "Tables"
TRANSCRIPTS = ROOT / "data" / "Transcripts"
N = 10  # words in a row that count as copied record text
BLOCKED = [r"^data/(Tables|Transcripts)/(?!\.gitkeep$)", r"^results/runs/(?!\.gitkeep$)", r"^logs/",
           r"\.parquet$", r"\.xlsx?$", r"\.ipynb$", r"_repeat\.csv$"]
# free-text columns whose words must never appear in a committed file
TEXT_COLUMNS = {"note.csv": ["note_text"], "patient_survey.csv": None, "provider_survey.csv": None}


def words(text):
    return re.findall(r"[a-z0-9]+", html.unescape(text).lower())


def note_shingles():
    """Every run of N words from the notes and transcripts, as a set of tuples. Empty if they are not on this machine."""
    csv.field_size_limit(10 ** 9)
    out = set()

    def add(text):
        w = words(text or "")
        out.update(tuple(w[i:i + N]) for i in range(len(w) - N + 1))

    for name, columns in TEXT_COLUMNS.items():
        path = TABLES / name
        if not path.exists():
            continue
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                for col, value in row.items():
                    if columns is None and not (col or "").startswith("open_ended"):
                        continue
                    if columns is None or col in columns:
                        add(value)
    for path in sorted(TRANSCRIPTS.glob("*.csv")):
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            lines = [row.get("Transcript", "") for row in csv.DictReader(f)]
        add(" ".join(lines))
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
        print("note: no notes, transcripts or survey answers found in data/, so the copied-text check is skipped; "
              "the file-name checks still run.")
    for f in files:
        if any(re.search(p, f) for p in BLOCKED):
            print(f"  BLOCKED  {f}: data or record file; it must never be committed")
            problems += 1
            continue
        path = ROOT / f
        if not shingles or not path.is_file() or path.stat().st_size > 20_000_000:
            continue
        try:
            w = words(path.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
        hits = sum(1 for i in range(len(w) - N + 1) if tuple(w[i:i + N]) in shingles)
        if hits:
            print(f"  BLOCKED  {f}: {hits} run(s) of {N}+ words copied from notes, transcripts or survey answers")
            problems += 1
    print(f"\n{len(files)} file(s) checked: " + ("OK, safe to commit." if not problems else
          f"{problems} problem(s). Unstage with: git restore --staged <file>"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
