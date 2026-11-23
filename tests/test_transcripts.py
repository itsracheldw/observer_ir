"""Visit transcripts (data/Tables/transcripts/<visit number>.xlsx or .csv): loading, matching, search and context labels.

Uses small tables and transcripts written for the tests in a temporary folder (no Observer records), so these run
in CI without data/Tables.
"""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import clinical, data  # noqa: E402
from core.retrieval import SYSTEMS, Searcher  # noqa: E402

HEADER = ["Timestamp", "Speaker", "Transcript", "Affect", "Proficiency"]


def needs_ranker_packages():
    """Skip when the committed re-ranker uses embeddings (models/ltr.json "dense") and sentence-transformers is missing
    (CI installs only requirements.txt)."""
    import importlib.util
    import json
    spec = json.loads((ROOT / "models" / "ltr.json").read_text(encoding="utf-8"))
    if spec.get("dense") and importlib.util.find_spec("sentence_transformers") is None:
        pytest.skip("the committed re-ranker uses embeddings: pip install -r requirements-dense.txt")


def write_xlsx(path, header, rows, title=None):
    """A transcript workbook like the ones in Box: optional title row, then the header, then one row per turn."""
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    if title:
        ws.append([title])
    ws.append(header)
    for r in rows:
        ws.append(r)
    wb.save(path)


def write_csv(path, header, rows, encoding="utf-8"):
    with open(path, "w", newline="", encoding=encoding) as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture
def tables(tmp_path, monkeypatch):
    monkeypatch.delenv("OBSERVER_TRANSCRIPTS", raising=False)
    t = tmp_path / "Tables"
    t.mkdir()
    write_csv(t / "visit_occurrence.csv", ["id", "person_id", "visit_start_date"],
              [[1, 1, "2024-01-05"], [2, 2, "2024-02-05"], [3, 3, "2024-03-05"]])
    write_csv(t / "person.csv", ["id", "gender_source_value", "race_source_value", "year_of_birth"],
              [[1, "F", "x", 1960], [2, "M", "x", 1970], [3, "F", "x", 1980]])
    write_csv(t / "note.csv", ["id", "visit_occurrence_id", "person_id", "note_type", "note_text"],
              [[1, 1, 1, "Progress Notes", "Follow up for knee pain. Plan: physical therapy."],
               [2, 2, 2, "Progress Notes", "Hypertension check. Continue lisinopril."]])
    write_csv(t / "condition_occurrence.csv", ["visit_occurrence_id", "condition_source_value", "concept_code", "is_primary_dx"],
              [[1, "Knee pain", "M25.561", "Y"], [2, "Hypertension", "I10", "Y"]])
    write_csv(t / "drug_exposure.csv", ["visit_occurrence_id", "description"], [[2, "LISINOPRIL 10 MG"]])
    return t


def add_transcripts(t):
    tr = t / "transcripts"
    tr.mkdir()
    write_xlsx(tr / "1.xlsx", HEADER, [["[00:01]", "Doctor", "Any chest pain lately?", "Interest/Attentiveness", None],
                                       ["[00:04]", "Patient", "Only my knee hurts when I climb stairs.", "Responsiveness/Engagement", None],
                                       [None, None, None, None, None],
                                       ["[00:09]", "Doctor", "Let me look that up on the screen.",
                                        "Interest/Attentiveness;\nResponsiveness/Engagement", "Computer use"]],
               title="Visit transcript")
    (tr / "~$1.xlsx").write_bytes(b"lock file Excel leaves while a workbook is open")
    # Windows-1252 export with a curly apostrophe, and a visit that has a transcript but no note or diagnosis
    write_csv(tr / "3.csv", [h.upper() for h in HEADER],
              [["[00:02]", "Patient", "I’ve had chest pain since Sunday.", "Responsiveness/Engagement", ""]],
              encoding="cp1252")
    write_xlsx(tr / "99.xlsx", HEADER, [["[00:01]", "Doctor", "Visit that is not in the export.", "", ""]])
    write_xlsx(tr / "notes about files.xlsx", HEADER, [["[00:01]", "Doctor", "Not a visit number.", "", ""]])
    return tr


def test_transcripts_are_required(tables, monkeypatch):
    with pytest.raises(data.DataError, match="transcripts"):
        data.load_visits(tables)  # no transcripts: stop and say so, never run on notes only by accident
    monkeypatch.setenv("OBSERVER_TRANSCRIPTS", "off")  # only to reproduce the notes-only comparison
    visits = data.load_visits(tables)
    assert [v["doc_id"] for v in visits] == ["V1", "V2"] and not any(v["has_transcript"] for v in visits)


def test_fingerprint_with_and_without_transcripts(tables):
    notes_only = data.fingerprint(tables)
    add_transcripts(tables)
    assert data.fingerprint(tables, transcripts=False) == notes_only  # the notes tables alone are unchanged
    assert data.fingerprint(tables) != notes_only  # the transcripts are part of the data used


def test_transcripts_join_their_visits(tables):
    add_transcripts(tables)
    files, odd = data.transcript_files(tables)
    assert sorted(files) == ["1", "3", "99"] and odd == ["notes about files.xlsx"]  # lock file ~$1.xlsx ignored
    assert files["1"].suffix == ".xlsx" and files["3"].suffix == ".csv"
    visits = {v["doc_id"]: v for v in data.load_visits(tables)}
    assert sorted(visits) == ["V1", "V2", "V3"]  # V3 has only a transcript; 99 is not in visit_occurrence
    v1 = visits["V1"]
    assert v1["has_transcript"] and v1["text"].startswith("[Progress Notes]")
    assert "[Transcript]\nDoctor: Any chest pain lately?\nPatient: Only my knee hurts" in v1["text"]
    assert v1["affect"] == "Interest/Attentiveness; Responsiveness/Engagement" and v1["proficiency"] == "Computer use"
    assert "[Transcript labels] affect: Interest/Attentiveness, Responsiveness/Engagement; proficiency: Computer use" in v1["text"]
    v3 = visits["V3"]
    assert v3["sex"] == "F" and v3["visit_date"] == "2024-03-05" and "Patient: I’ve had chest pain" in v3["text"]
    assert not visits["V2"]["has_transcript"]


def test_transcripts_can_be_turned_off(tables, monkeypatch):
    plain = data.fingerprint(tables)
    add_transcripts(tables)
    monkeypatch.setenv("OBSERVER_TRANSCRIPTS", "off")
    assert data.fingerprint(tables) == plain
    assert [v["doc_id"] for v in data.load_visits(tables)] == ["V1", "V2"]


def test_questions_in_transcripts_are_not_mentions(tables):
    add_transcripts(tables)
    visits = {v["doc_id"]: v for v in data.load_visits(tables)}
    assert clinical.classify_mentions(visits["V1"], "chest pain") == {"affirmed": 0, "negated": 0, "family": 0, "historical": 0}
    assert clinical.classify_mentions(visits["V3"], "chest pain")["affirmed"] == 1


def test_transcript_text_and_labels_are_searchable(tables):
    needs_ranker_packages()
    add_transcripts(tables)
    visits = data.load_visits(tables)
    s = Searcher(visits, SYSTEMS["observer_sparse"])
    assert s.search("chest pain", k=3)[0]["doc_id"] == "V3"  # said by the patient, not just asked
    assert s.search("computer use", k=3)[0]["doc_id"] == "V1"
    assert "V3" in [r["doc_id"] for r in Searcher(visits, SYSTEMS["observer_ltr"]).search("chest pain", k=3)]


def test_xlsx_wins_over_csv_for_the_same_visit(tables):
    tr = add_transcripts(tables)
    write_csv(tr / "1.csv", HEADER, [["[00:01]", "Doctor", "An older CSV copy.", "", ""]])
    files, _ = data.transcript_files(tables)
    assert files["1"].name == "1.xlsx"
    assert "older CSV copy" not in {v["doc_id"]: v for v in data.load_visits(tables)}["V1"]["text"]


def test_xlsx_transcript_sheet_need_not_be_first(tmp_path):
    from openpyxl import Workbook
    wb = Workbook()
    wb.active.title = "Notes"
    wb.active.append(["Some other sheet"])
    ws = wb.create_sheet("Annotations")
    ws.append(HEADER)
    ws.append(["[00:01]", "Patient", "The new inhaler helps.", "Responsiveness/Engagement", None])
    wb.save(tmp_path / "7.xlsx")
    t = data.read_transcript(tmp_path / "7.xlsx")
    assert t["text"] == "Patient: The new inhaler helps." and t["affect"] == ["Responsiveness/Engagement"]


def test_ranker_trained_on_other_data_is_refused(monkeypatch, tmp_path):
    from core import retrieval
    monkeypatch.setattr(data, "TABLES", tmp_path)
    (tmp_path / "note.csv").write_text("id\n", encoding="utf-8")
    current = data.fingerprint(tmp_path)
    retrieval.check_ranker_data({"data": current}, "ltr.json")  # trained on this data: fine
    with pytest.raises(retrieval.RankerMismatch, match="retrain"):
        retrieval.check_ranker_data({"data": "bc3b04e89390"}, "ltr.json")  # e.g. the old notes-only model
    monkeypatch.setenv("OBSERVER_TRANSCRIPTS", "off")
    retrieval.check_ranker_data({"data": "bc3b04e89390"}, "ltr.json")  # notes-only comparison runs


def test_macos_hidden_files_do_not_change_the_fingerprint(tables):
    add_transcripts(tables)
    before, before_t = data.fingerprint(tables), data.transcripts_fingerprint(tables)
    (tables / "._note.csv").write_bytes(b"\x00\x05\x16\x07 macOS metadata")
    (tables / "transcripts" / "._1.xlsx").write_bytes(b"\x00\x05\x16\x07 macOS metadata")
    assert data.fingerprint(tables) == before and data.transcripts_fingerprint(tables) == before_t


def test_same_records_match_even_when_files_differ(tables, tmp_path, monkeypatch):
    """Windows (CRLF) and Mac (LF) copies of the same export: file fingerprints differ, the records fingerprint
    doesn't, so a re-ranker trained on one is accepted on the other."""
    import shutil
    from core import retrieval
    add_transcripts(tables)
    other = tmp_path / "Other"
    shutil.copytree(tables, other)
    for p in other.glob("*.csv"):
        p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    (other / "observation.csv").write_text("id\n1\n", encoding="utf-8")  # a table the system doesn't read
    a, b = data.load_visits(tables), data.load_visits(other)
    assert data.fingerprint(tables) != data.fingerprint(other)
    assert data.content_fingerprint(a) == data.content_fingerprint(b)
    spec = {"data": data.fingerprint(tables), "content": data.content_fingerprint(a)}
    monkeypatch.setattr(data, "TABLES", other)
    retrieval.check_ranker_data(spec, "ltr.json", b)  # same records: accepted
    with pytest.raises(retrieval.RankerMismatch):
        retrieval.check_ranker_data({"data": "bc3b04e89390", "content": "000000000000"}, "ltr.json", b)
