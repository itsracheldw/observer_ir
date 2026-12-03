"""Print the fingerprints that tell two machines' data apart (no record text): notes tables, transcripts, visits.

    python scripts/data_fingerprints.py

Reported results used notes bc3b04e89390, full data dfcb6abf7fd1, 104 visits.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.data import (TABLES, content_fingerprint, fingerprint, load_visits, transcript_files,  # noqa: E402
                       transcripts_fingerprint)

print("notes tables   ", fingerprint(transcripts=False), "(expected bc3b04e89390)")
print("transcripts    ", transcripts_fingerprint(), f"({len(transcript_files(TABLES)[0])} files)")
print("full data      ", fingerprint(), "(expected dfcb6abf7fd1)")
print("csv files      ", ", ".join(sorted(p.name for p in Path(TABLES).glob("*.csv") if not p.name.startswith("."))))
import hashlib  # noqa: E402
print("per table (compare line by line with the other machine):")
for p in sorted(Path(TABLES).glob("*.csv")):
    if not p.name.startswith("."):
        print(f"  {p.name:<28} {hashlib.sha256(p.read_bytes()).hexdigest()[:12]}  {p.stat().st_size} bytes")
visits = load_visits()
print("visits loaded  ", len(visits), "(expected 104)")
print("visit records  ", content_fingerprint(visits))
