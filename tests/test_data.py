"""Document builder (protocol 2.1, 3.1): tables, columns, lab window, concept names, order of sources."""
import subprocess
import sys
from pathlib import Path

from pipeline.data import column_check, load_corpus


def text_of(corpus, vid, kind=None):
    return "\n".join(s.text for s in corpus.docs[vid] if kind is None or s.kind == kind)


def test_visits_and_sources(toy_data):
    c = load_corpus(*toy_data)
    assert c.visits == [1, 2]
    kinds = [s.kind for s in c.docs[1]]
    assert kinds == ["note", "note", "transcript", "structured", "patient_survey", "labs"]
    assert [s.kind for s in c.docs[2]] == ["note", "transcript", "structured", "labs"]


def test_progress_note_first_with_header_and_html_decoded(toy_data):
    c = load_corpus(*toy_data)
    first, second = [s.text for s in c.docs[1] if s.kind == "note"]
    assert first.startswith("note_date: 2024-03-02\nnote_type: Progress Notes\nnote_status: signed")
    assert "progress words here" in first
    assert "other words & more" in second and "&amp;" not in second


def test_bare_ids_left_out_and_concept_names_in(toy_data):
    c = load_corpus(*toy_data)
    text = text_of(c, 1)
    for col in ("id:", "person_id", "provider_id", "visit_occurrence_id", "procedure_id", "concept_id"):
        assert f"\n{col}" not in "\n" + text
    assert "condition_concept_name: official zork name" in text
    assert "gender_concept_name: conceptone" in text
    assert "concept_code: Z99.1" in text
    assert "year_of_birth: 1950" in text and "year_of_birth: 1970" in text   # person and provider


def test_excluded_tables_never_in_text(toy_data):
    c = load_corpus(*toy_data)
    assert all("forbiddenmarker" not in text_of(c, v) for v in c.visits)


def test_lab_window_and_latest_per_test(toy_data):
    c = load_corpus(*toy_data)
    labs = text_of(c, 1, "labs")
    assert "ord_value: newer" in labs and "ord_value: old" not in labs     # latest of labx/compa
    assert "ord_value: late" in labs                                       # +30 days
    for out in ("tooold", "toolate", "nodate"):
        assert out not in labs
    assert "person_display_id" not in labs
    assert c.counts["lab_rows"] == {1: 2, 2: 1}


def test_transcript_lines_in_time_order(toy_data):
    c = load_corpus(*toy_data)
    lines = text_of(c, 1, "transcript").split("\n")
    assert lines == ["[00:00:01] S2: first line [A/P]", "[00:00:05] S1: second line"]
    no_codes = load_corpus(*toy_data, transcript_codes=False)
    assert "[A/P]" not in text_of(no_codes, 1, "transcript")


def test_survey_rendered_as_column_value(toy_data):
    c = load_corpus(*toy_data)
    assert text_of(c, 1, "patient_survey") == "visit_related_4: 3\nopen_ended_1: free answer words"


def test_column_check_and_counts(toy_data):
    c = load_corpus(*toy_data)
    assert column_check(c) == {}
    assert c.counts["transcript_rows"] == {1: 2, 2: 1}
    assert c.counts["rows"]["note.csv"] == {1: 2, 2: 1}


def test_count_script_matches_builder(toy_data, tmp_path):
    out = tmp_path / "counts.csv"
    script = Path(__file__).resolve().parent.parent / "scripts" / "count_rows.py"
    subprocess.run([sys.executable, str(script), "--tables", str(toy_data[0]), "--transcripts", str(toy_data[1]),
                    "--out", str(out)], check=True, capture_output=True)
    rows = out.read_text(encoding="utf-8").splitlines()
    assert "lab_rows_in_window,labs.csv,1,2" in rows and "lab_rows_in_window,labs.csv,2,1" in rows
    assert "transcript_rows,,1,2" in rows and "table_rows,note.csv,1,2" in rows
