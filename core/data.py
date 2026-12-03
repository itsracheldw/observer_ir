"""Load the Observer OMOP tables, and the visit transcripts if present, into one record per visit.

All visits come from the live Observer export. The source field is kept for compatibility; every visit is "real".

Transcripts: data/Tables/transcripts/<visit number>.xlsx (or .csv), one file per visit (inside data/Tables, so git
ignores them). Columns: Timestamp, Speaker, Transcript, Affect, Proficiency; for .xlsx the first sheet with a
Transcript column is read (in the Box files it is called "Annotations"). The file
name is the visit_occurrence id, so 123.xlsx belongs to visit V123. Each line is added to the visit's text as "Speaker: words", after the clinic notes, and the
Affect and Proficiency labels are kept as visit fields and as one searchable line. The system runs with transcripts:
loading stops with a clear message when data/Tables/transcripts/ has none. OBSERVER_TRANSCRIPTS=off leaves them out,
only to reproduce the notes-only comparison; the data fingerprint covers exactly the files that were used.
"""
import csv
import html
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "data" / "Tables"
# The answer key every evaluation script scores against by default: the category query set (data/category_queries.csv,
# 200 queries = 8 categories x 5 topic areas x 5 wordings) with Rachel's relevance labels, imported by
# eval/import_category_labels.py into data/golden_category.jsonl. Until that file exists, the earlier LLM-assisted key
# (data/golden_llm.jsonl) is used, with a warning. The earlier keys stay as reference only: OBSERVER_GOLDEN=<path>
# scores against one of them, e.g. OBSERVER_GOLDEN=data/golden_llm.jsonl or data/golden_set.jsonl (code-based).
# STRUCTURED is the code-based key, which the older label scripts (structured_labels, make_split, import_labels,
# import_silver_standard) read and write.
STRUCTURED = ROOT / "data" / "golden_set.jsonl"
CATEGORY_QUERIES = ROOT / "data" / "category_queries.csv"
CATEGORY_KEY = ROOT / "data" / "golden_category.jsonl"
REFERENCE_KEY = ROOT / "data" / "golden_llm.jsonl"
GOLDEN = Path(os.getenv("OBSERVER_GOLDEN") or (CATEGORY_KEY if CATEGORY_KEY.exists() else REFERENCE_KEY))
if not GOLDEN.is_absolute():
    GOLDEN = ROOT / GOLDEN
if GOLDEN == REFERENCE_KEY and not os.getenv("OBSERVER_GOLDEN"):
    print("note: no category answer key yet (data/golden_category.jsonl); scoring against the earlier reference key. "
          "Import Rachel's labels with: python eval/import_category_labels.py <sheet> --write", file=sys.stderr)
NOTE_ORDER = {"Progress Notes": 0, "Result Encounter Note": 1, "Patient Instructions": 2, "Addendum Note": 3}
TRANSCRIPT_DIR = "transcripts"


class DataError(ValueError):
    """The data on this machine is not what the system needs (for example, the transcripts are missing)."""
TRANSCRIPT_TYPES = (".xlsx", ".csv")  # when both exist for a visit, the .xlsx is used


def transcripts_on():
    """Transcripts are used unless OBSERVER_TRANSCRIPTS is off (off / 0 / no / false)."""
    return os.getenv("OBSERVER_TRANSCRIPTS", "on").strip().lower() not in ("off", "0", "no", "false")


def transcript_files(tables=TABLES):
    """{visit id: path} for data/Tables/transcripts/<number>.xlsx (or .csv), plus the names of files that are not a
    number. Excel's temporary lock files (~$...) and hidden files are ignored."""
    folder = Path(tables) / TRANSCRIPT_DIR
    found, odd = {}, []
    files = [p for p in folder.iterdir() if p.is_file()] if folder.is_dir() else []
    for p in sorted(files, key=lambda p: (TRANSCRIPT_TYPES.index(p.suffix.lower()) if p.suffix.lower() in
                                          TRANSCRIPT_TYPES else 9, p.name)):
        if p.suffix.lower() not in TRANSCRIPT_TYPES or p.name.startswith(("~$", ".")):
            continue
        stem = p.stem.strip()
        if not stem.isdigit():
            odd.append(p.name)
        elif str(int(stem)) not in found:  # .xlsx sorts first, so it wins over a .csv of the same visit
            found[str(int(stem))] = p
    return found, odd


def _open_text(path):
    """Spreadsheet exports come as UTF-8 (with or without a byte-order mark) or Windows-1252."""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _labels(value):
    return [x.strip() for x in re.split(r"[;\n]", clean(value)) if x.strip()]


def _cell(value):
    return "" if value is None else str(value)


def transcript_rows(path):
    """Rows of one transcript file as dicts with lower-case column names. For .xlsx: the first sheet that has a
    "Transcript" column (whatever the sheet is called or where it sits), starting below that header row, so a title
    row above the header is fine."""
    if Path(path).suffix.lower() == ".xlsx":
        import warnings
        from openpyxl import load_workbook
        with warnings.catch_warnings():  # e.g. "Print area cannot be set to Defined name": a print setting, harmless
            warnings.simplefilter("ignore", UserWarning)
            wb = load_workbook(path, read_only=True, data_only=True)
        try:
            for ws in wb.worksheets:
                header, rows = None, []
                for values in ws.iter_rows(values_only=True):
                    cells = [_cell(v).strip() for v in values]
                    if header is None:
                        if "transcript" in [c.lower() for c in cells]:
                            header = [c.lower() for c in cells]
                        continue
                    if any(cells):
                        rows.append(dict(zip(header, cells)))
                if header is not None:
                    yield from rows
                    return
        finally:
            wb.close()
        return
    import io
    for row in csv.DictReader(io.StringIO(_open_text(path), newline="")):
        yield {(k or "").strip().lower(): _cell(v) for k, v in row.items()}


def read_transcript(path):
    """One transcript file -> {"text", "turns", "affect", "proficiency"}. Header names are matched case-insensitively."""
    lines, affect, proficiency = [], [], []
    for row in transcript_rows(path):
        said = " ".join(clean(row.get("transcript")).split())
        if said:
            lines.append(f"{clean(row.get('speaker')) or 'Speaker'}: {said}")
        affect += [x for x in _labels(row.get("affect")) if x not in affect]
        proficiency += [x for x in _labels(row.get("proficiency")) if x not in proficiency]
    return {"text": "\n".join(lines), "turns": len(lines), "affect": affect, "proficiency": proficiency}


def load_transcripts(tables=TABLES):
    """{visit id: transcript} for every numbered transcript file (empty when the folder is missing or turned off)."""
    if not transcripts_on():
        return {}
    files, _ = transcript_files(tables)
    out = {vid: read_transcript(p) for vid, p in files.items()}
    return {vid: t for vid, t in out.items() if t["turns"]}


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
    """One record per visit: notes (progress notes first, HTML decoded), the transcript if there is one, diagnoses
    (primary first), ICD codes, medications, and patient demographics. Visits with no note, diagnosis or transcript are
    skipped; a transcript whose visit is not in visit_occurrence is skipped too (it has no date or patient)."""
    visits = {r["id"]: r for r in read_table(tables, "visit_occurrence")}
    persons = {r["id"]: r for r in read_table(tables, "person")}
    notes, conds, drugs = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in read_table(tables, "note"):
        notes[r["visit_occurrence_id"]].append(r)
    for r in read_table(tables, "condition_occurrence"):
        conds[r["visit_occurrence_id"]].append(r)
    for r in read_table(tables, "drug_exposure"):
        drugs[r["visit_occurrence_id"]].append(r)
    if visits and transcripts_on() and not transcript_files(tables)[0]:
        raise DataError("no visit transcripts in data/Tables/transcripts/: copy the <visit number>.xlsx files from the "
                        "Box folder there (OBSERVER_TRANSCRIPTS=off only to reproduce the notes-only comparison)")
    talks = {vid: t for vid, t in load_transcripts(tables).items() if vid in visits}

    records = []
    for vid in sorted(set(notes) | set(conds) | set(talks), key=int):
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
            "text": "\n\n".join([f"[{n['note_type']}] {html.unescape(n['note_text']).strip()}" for n in vnotes
                                  if clean(n["note_text"])] + transcript_block(talks.get(vid))),
            # (diagnosis, ICD-10 code) pairs, primary first, for the page; the joined fields above stay as they are
            "conditions": [[clean(c["condition_source_value"]), clean(c["concept_code"])] for c in vconds
                           if clean(c["condition_source_value"]) or clean(c["concept_code"])],
            "has_note": any(clean(n["note_text"]) for n in vnotes),
            "has_transcript": vid in talks,
            "affect": "; ".join(talks[vid]["affect"]) if vid in talks else "",
            "proficiency": "; ".join(talks[vid]["proficiency"]) if vid in talks else "",
            "sex": clean(person.get("gender_source_value")) or "unknown",
            "race": clean(person.get("race_source_value")) or "unknown",
            "age": int(date[:4]) - int(birth) if date[:4].isdigit() and birth.isdigit() else None,
        })
    return records


def transcript_block(t):
    """The transcript as text blocks to add after the notes: the conversation, then its labels (searchable)."""
    if not t:
        return []
    labels = "; ".join(x for x in (f"affect: {', '.join(t['affect'])}" if t["affect"] else "",
                                   f"proficiency: {', '.join(t['proficiency'])}" if t["proficiency"] else "") if x)
    return [f"[Transcript]\n{t['text']}"] + ([f"[Transcript labels] {labels}"] if labels else [])


def load_jsonl(path=GOLDEN):
    """Records of a .jsonl file. Answer-key records marked restrict_to_export (the LLM-assisted labels, which cover 226
    visit numbers) keep only labels for visits in the local export, and a question left with no relevant visit is
    dropped, so recall is measured over visits the system can actually find. Without the data (CI) nothing changes."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if any(r.get("restrict_to_export") for r in rows) and (TABLES / "note.csv").exists():
        ids = _export_ids(TABLES)
        if ids:
            for r in rows:
                if r.get("restrict_to_export"):
                    r["expected_output"] = {v: x for v, x in r["expected_output"].items() if v in ids}
            rows = [r for r in rows if not r.get("restrict_to_export") or any(r["expected_output"].values())]
    return rows



def per_category(examples, n):
    """At most n questions per category, spread over its topics and wordings, in the original order otherwise. Pick k
    comes from topic k mod (number of topics) and that topic's (k mod 5)-th wording, and each category continues the
    count where the previous one stopped: with 3 dev topics per category, 5 picks cover every topic and all five
    wordings, and 3 picks still cover every topic and spread the five wordings evenly across categories. For the slow
    model evaluations. n = None or 0 keeps everything."""
    if not n:
        return examples
    by_cat = {}
    for e in examples:
        by_cat.setdefault(e.get("category"), {}).setdefault(e.get("topic_id") or e["id"], []).append(e)
    keep = set()
    for ci, topics in enumerate(by_cat.values()):
        queues = list(topics.values())
        total = min(n, sum(map(len, queues)))
        k = ci * n  # each category starts where the last one stopped, so small n still covers all five wordings
        while sum(e["id"] in keep for q in queues for e in q) < total:
            q = queues[k % len(queues)]
            free = [e for e in q[k % len(q):] + q[:k % len(q)] if e["id"] not in keep]
            if free:
                keep.add(free[0]["id"])
            k += 1
    return [e for e in examples if e["id"] in keep]


_EXPORT_IDS = {}


def _export_ids(tables):
    """Visit IDs the system can search in this export (cached per folder)."""
    key = str(tables)
    if key not in _EXPORT_IDS:
        try:
            _EXPORT_IDS[key] = {v["doc_id"] for v in load_visits(tables)}
        except (DataError, OSError, ValueError):
            _EXPORT_IDS[key] = set()
    return _EXPORT_IDS[key]


CONTENT_FIELDS = ("doc_id", "visit_date", "sex", "age", "diagnosis", "icd_code", "medications", "text", "affect",
                  "proficiency")


def content_fingerprint(visits):
    """Hash of what the system actually searches (the loaded visit records), with line endings normalized. Two
    machines with the same records get the same value even if the files differ byte for byte (Windows vs Mac line
    endings, column order, extra columns or tables the system doesn't read)."""
    import hashlib
    h = hashlib.sha256()
    for v in sorted(visits, key=lambda v: v["doc_id"]):
        rec = {k: v.get(k) for k in CONTENT_FIELDS}
        rec = {k: x.replace("\r\n", "\n").replace("\r", "\n") if isinstance(x, str) else x for k, x in rec.items()}
        h.update(json.dumps(rec, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()[:12]


def transcripts_fingerprint(tables=TABLES):
    """Hash of the transcript files alone, so two machines can see whether their transcripts are identical."""
    import hashlib
    h = hashlib.sha256()
    for vid, p in sorted(transcript_files(tables)[0].items(), key=lambda x: int(x[0])):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def fingerprint(tables=TABLES, transcripts=None):
    """Short hash of the data files (names, sizes, contents) so every run records exactly which data it used. Covers
    the transcripts when they are used (transcripts=None: as OBSERVER_TRANSCRIPTS says); fingerprint(transcripts=False)
    is the notes tables alone, bc3b04e89390 for the export the reported results came from."""
    import hashlib
    h = hashlib.sha256()
    files = [(p.name, p) for p in sorted(Path(tables).glob("*.csv")) if not p.name.startswith(".")]  # macOS ._ files
    if transcripts_on() if transcripts is None else transcripts:
        files += [(f"{TRANSCRIPT_DIR}/{p.name}", p) for _, p in sorted(transcript_files(tables)[0].items(),
                                                                    key=lambda x: int(x[0]))]
    for name, p in files:
        h.update(name.encode())
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()[:12]
