"""Load the Observer OMOP tables into one record per visit.

All visits come from the live Observer export. The source field is kept for compatibility; every visit is "real".
"""
import csv
import html
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "data" / "Tables"
GOLDEN = ROOT / "data" / "golden_set.jsonl"
NOTE_ORDER = {"Progress Notes": 0, "Result Encounter Note": 1, "Patient Instructions": 2, "Addendum Note": 3}


def read_table(tables, name):
    path = Path(tables) / f"{name}.csv"
    if not path.exists():
        return []
    csv.field_size_limit(10 ** 9)
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def clean(value):
    value = (value or "").strip()
    return "" if value.upper() in {"NULL", "NA", "NAN"} else value


def load_visits(tables=TABLES):
    """One record per visit: notes (progress notes first, HTML decoded), diagnoses (primary first), ICD codes,
    medications, and patient demographics. Visits with neither a note nor a diagnosis are skipped."""
    visits = {r["id"]: r for r in read_table(tables, "visit_occurrence")}
    persons = {r["id"]: r for r in read_table(tables, "person")}
    notes, conds, drugs = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in read_table(tables, "note"):
        notes[r["visit_occurrence_id"]].append(r)
    for r in read_table(tables, "condition_occurrence"):
        conds[r["visit_occurrence_id"]].append(r)
    for r in read_table(tables, "drug_exposure"):
        drugs[r["visit_occurrence_id"]].append(r)

    records = []
    for vid in sorted(set(notes) | set(conds), key=int):
        visit = visits.get(vid, {})
        pid = clean(visit.get("person_id")) or next((n["person_id"] for n in notes[vid]), "")
        person = persons.get(pid, {})
        vnotes = sorted(notes[vid], key=lambda n: (NOTE_ORDER.get(n["note_type"], 9), int(n["id"])))
        vconds = sorted(conds[vid], key=lambda c: c["is_primary_dx"] != "Y")
        date = clean(visit.get("visit_start_date"))
        birth = clean(person.get("year_of_birth"))
        records.append({
            "doc_id": f"V{vid}",
            "patient_id": f"P{pid}" if pid else "",
            "source": "real",
            "visit_date": date,
            "diagnosis": "; ".join(clean(c["condition_source_value"]) for c in vconds if clean(c["condition_source_value"])),
            "icd_code": "; ".join(clean(c["concept_code"]) for c in vconds if clean(c["concept_code"])),
            "medications": "; ".join(clean(d["description"]) for d in drugs[vid] if clean(d["description"])),
            "text": "\n\n".join(f"[{n['note_type']}] {html.unescape(n['note_text']).strip()}" for n in vnotes if clean(n["note_text"])),
            "sex": clean(person.get("gender_source_value")) or "unknown",
            "race": clean(person.get("race_source_value")) or "unknown",
            "age": int(date[:4]) - int(birth) if date[:4].isdigit() and birth.isdigit() else None,
        })
    return records


def load_jsonl(path=GOLDEN):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def fingerprint(tables=TABLES):
    """Short hash of the data files (names, sizes, contents) so every run records exactly which data it used."""
    import hashlib
    h = hashlib.sha256()
    for p in sorted(Path(tables).glob("*.csv")):
        h.update(p.name.encode())
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()[:12]
