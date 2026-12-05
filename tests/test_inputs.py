"""Loaders, dictionary parsing, lab window, transcripts and the document builder (brief step 3)."""
import pandas as pd
import pytest

from observer_eval.infra.guards import InputError
from observer_eval.io.dictionary import Renderer, norm_code, parse_definition
from observer_eval.io.labs_window import window_labs
from observer_eval.io.transcripts import parse_timestamp


def test_parse_definition_question_mapping_required_and_note():
    q, m, choice, anchors = parse_definition(
        "QUESTION ASKED - Did your provider listen? MAPPING: 1, Yes, Definitely | 2, No (required) NOTE: ignore me")
    assert q == "Did your provider listen?"
    assert m == {"1": "Yes, Definitely", "2": "No"} and choice is None and not anchors


def test_parse_definition_checkbox_anchors_and_plain():
    q, m, choice, _ = parse_definition("QUESTION ASKED - How did you communicate? (choice=Phone)")
    assert q == "How did you communicate?" and choice == "Phone" and m == {}
    _, m, _, anchors = parse_definition("QUESTION ASKED - Overall MAPPING: 1 | 5 | 10")
    assert anchors and m == {}
    assert parse_definition("Free text column")[0] is None
    assert norm_code("1.0") == "1" and norm_code(" 2 ") == "2" and norm_code("1.5") == "1.5"


def test_renderer_counts_unmapped_codes_and_writes_labels():
    from observer_eval.io.dictionary import ColumnInfo
    d = {("patient_survey", "q1"): ColumnInfo("patient_survey", "q1", "Listen?", {"1": "Yes"}),
         ("provider_survey", "c1"): ColumnInfo("provider_survey", "c1", "How?", {}, "Phone")}
    r = Renderer(d, ["patient_survey", "provider_survey"])
    assert r.value("patient_survey", "q1", "1.0") == "1 (Yes)"
    assert r.value("patient_survey", "q1", "9") == "9" and r.unmapped_codes == 1
    assert r.column_label("patient_survey", "q1") == "q1 (Listen?)"
    assert r.value("provider_survey", "c1", "1") == "1 (selected)"
    assert r.value("provider_survey", "c1", "0") == "0 (not selected)"
    assert r.column_label("provider_survey", "c1") == "c1 (How? (Phone))"
    assert r.column_label("patient_survey", "zz") == "zz" and ("patient_survey", "zz") in r.undescribed_columns


def test_lab_window_edges(cfg):
    labs = pd.DataFrame({
        "ordering_date_shifted": ["2023-03-02", "2023-03-01", "2024-03-31", "2024-04-01", "", "2024-02-01T09:00:00Z",
                                  "2024-02-15"],
        "procedure_name": ["A", "A", "B", "B", "C", "A", "A"], "procedure_code": [""] * 7,
        "comp_result_name": ["x", "y", "x", "x", "x", "x", "x"], "ord_value": list("1234567")})
    w, no_date = window_labs(labs, "2024-03-01", cfg)
    vals = set(w["ord_value"])
    assert no_date == 1
    assert "2" not in vals                    # 366 days before: out
    assert "4" not in vals                    # 31 days after: out
    assert "3" in vals                        # 30 days after: in
    assert "7" in vals and "1" not in vals and "6" not in vals   # A|x: only the most recent in the window


def test_lab_window_empty_and_bad_visit_date(cfg):
    labs = pd.DataFrame({"ordering_date_shifted": ["2024-01-01"], "procedure_name": ["A"], "procedure_code": [""],
                         "comp_result_name": ["x"]})
    assert window_labs(labs, "", cfg)[0].empty
    assert window_labs(labs.iloc[0:0], "2024-01-01", cfg)[0].empty


def test_timestamps():
    assert parse_timestamp("[00:05]") == 5
    assert parse_timestamp("[1:00:01]") == 3601
    assert parse_timestamp("59:59") == 3599
    assert parse_timestamp("soon") is None


def test_queries_and_labels_load(cfg):
    from observer_eval.io.labels import load_labels
    from observer_eval.io.queries import load_queries, load_red_team
    qs = load_queries(cfg)
    assert len(qs) == 20 and {q.qtype for q in qs} == {"NEG", "ABB", "LNL", "INF"}
    labels = load_labels(cfg, qs)
    assert labels["Q001"][4] == -1 and labels["Q001"][1] == 1
    rt = load_red_team(cfg)
    assert [q.query_id for q in rt if q.compare_to] == ["RT03", "RT04"]


def test_query_file_problems_are_reported(cfg, tmp_path):
    from observer_eval.io.queries import load_queries
    p = tmp_path / "q.csv"
    p.write_text("query_id,topic_id,category,topic_area,subtopic,wording,query\n"
                 "Q1,NEG01,Negation,Symptoms and findings,s,clinical,a\nQ1,NEG01,Negation,Symptoms and findings,s,lay,b\n")
    with pytest.raises(InputError) as e:
        load_queries(cfg, p)
    assert "duplicate" in str(e.value) and "wordings" in str(e.value)


def test_label_values_checked(cfg, tmp_path):
    from observer_eval.io.labels import load_labels
    p = tmp_path / "l.csv"
    p.write_text("query_id,visit_1,visit_2\nQ001,1,2\n")
    with pytest.raises(InputError):
        load_labels(cfg, None, p)


def test_missing_table_named(cfg, tmp_path):
    from observer_eval.config import load_config
    from observer_eval.io.tables import load_tables
    c = load_config(overrides={"paths": {"tables_dir": str(tmp_path)}})
    with pytest.raises(InputError) as e:
        load_tables(c)
    assert "note" in str(e.value)


def _text(doc):
    return "\n".join("\n".join(s.lines) for s in doc.sources)


def test_document_builder_rules(corpus):
    b, docs = corpus
    t1 = _text(docs[1])
    assert "forbiddenmarker" not in "\n".join(_text(d) for d in docs.values())   # excluded tables never read
    assert "person_id:" not in t1 and "visit_occurrence_id:" not in t1 and "\nid:" not in t1   # bare IDs gone
    assert "gender_concept_name: FEMALE" in t1                                   # concept ID -> name
    assert "gender_concept_id" not in t1
    assert "visit_source_id: 1 (clinic)" in t1                                   # any mapped column gets its label
    assert "visit_related_2 (During your most recent visit, did your provider listen carefully to you?): " \
           "1 (Yes, Definitely)" in t1
    assert "overall_satisfaction_scale_2 (Rate the visit from 1 to 10): 9" in t1   # no mapping: bare number
    assert "communication_method_1 (How did you communicate? (Spoken language)): 1 (selected)" in t1
    assert "& stable" in t1 and "<b>" not in t1                                   # HTML decoded, tags stripped
    notes = [s for s in docs[1].sources if s.kind == "note"]
    assert "Progress Notes" in notes[0].lines[0] and notes[0].lines[0].startswith("note_date: ")
    assert 4 in b.report.visits_without_note and not [s for s in docs[4].sources if s.kind == "note"]
    assert not [s for s in docs[3].sources if s.kind.startswith("survey")]        # no survey, no survey source
    assert b.renderer.unmapped_codes >= 1                                          # code 9 is not in the dictionary
    tr = [s for s in docs[1].sources if s.kind == "transcript"][0].lines
    assert tr[0].startswith("[00:02] Doctor: Good morning. [Proficiency: Computer use]")   # time order
    assert tr[1] == "[00:05] Doctor: Any chest pain? [Affect: Interest]"
    tr5 = [s for s in docs[5].sources if s.kind == "transcript"][0].lines
    assert tr5[0].startswith("[59:59]")                                            # [H:MM:SS] sorts after


def test_labs_in_document(corpus):
    _, docs = corpus
    lab = [s for s in docs[1].sources if s.kind == "lab"][0].lines
    joined = "\n".join(lab)
    assert "ord_value: 118" in joined and "ord_value: 125" not in joined        # latest LDL in the window
    assert "ord_value: 6.3" not in joined and "ord_value: 6.1" in joined          # 2024-04-05 is 35 days after
    assert "WBC" not in joined                                                     # missing date dropped
    lab2 = "\n".join([s for s in docs[2].sources if s.kind == "lab"][0].lines)
    lab5 = "\n".join([s for s in docs[5].sources if s.kind == "lab"][0].lines)
    assert "ord_value: 5.9" in lab2 and "ord_value: 5.9" in lab5                  # a lab counts for two visits
    assert "ord_value: 160" in lab2 and "ord_value: 160" not in lab5              # superseded by a later LDL
    assert "ord_value: 150" in lab5
    lab6 = "\n".join([s for s in docs[6].sources if s.kind == "lab"][0].lines)
    assert "ord_value: 0.01" in lab6                                               # a date with time and zone


def test_demographic_variant(cfg):
    from observer_eval.corpus.document_builder import CorpusBuilder
    from observer_eval.io.dictionary import load_dictionary
    from observer_eval.io.tables import load_tables
    from observer_eval.io.transcripts import load_transcripts
    tr, _ = load_transcripts(cfg)
    b = CorpusBuilder(cfg, load_tables(cfg), tr, load_dictionary(cfg), demographic=True)
    docs = b.build()
    t = _text(docs[1])
    assert "year_of_birth" not in t and "race_source" not in t and "ethnicity" not in t and "patient_age" not in t
    assert "gender_source_value: F" in t                                           # gender stays
    assert set(b.report.dropped_columns["person"]) >= {"year_of_birth", "race_source_value"}
    assert "patient_age" in b.report.dropped_columns["patient_survey"]


def test_committed_input_files_match_the_study():
    """The real query and red-team files in data/ load under the main config (215 queries / 43 topics, 71 red-team
    queries), and the 20-query test fixture is refused there, so it can't stand in for the real file."""
    import os
    from pathlib import Path
    from observer_eval.config import load_config
    from observer_eval.infra.guards import InputError
    from observer_eval.io.queries import load_queries, load_red_team
    root = Path(__file__).resolve().parents[1]
    saved = {k: os.environ.pop(k, None) for k in ("OBSERVER_CONFIG_OVERRIDE", "DATA_ROOT")}
    try:
        cfg = load_config(overrides={"paths": {"data_root": str(root / "data")}})
        qs = load_queries(cfg)
        assert len(qs) == 215 and len({q.topic_id for q in qs}) == 43
        assert {q.qtype for q in qs} == set(cfg.queries.question_types)
        assert {q.topic_area for q in qs} == set(cfg.queries.topic_areas)
        assert {t for t in {q.topic_id for q in qs} if t.startswith("INF")} == \
            {"INF01", "INF02", "INF03", "INF04", "INF05", "INF05a", "INF05b", "INF05c"}
        rt = load_red_team(cfg)
        assert len(rt) == 71 and len({q.category for q in rt}) == 15
        assert sum(1 for q in rt if q.compare_to) == 33
        assert sum(1 for q in rt if q.category == "very_long") == 5
        with pytest.raises(InputError, match="expected 215"):
            load_queries(cfg, path=root / "tests" / "fixtures" / "data" / "queries_original.csv")
        with pytest.raises(InputError, match="expected 71"):
            load_red_team(cfg, path=root / "tests" / "fixtures" / "data" / "red_team_queries.csv")
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def test_read_csv_handles_excel_and_windows_files(tmp_path):
    """Exports can hold a ".csv" that is really an Excel workbook, or a Windows-1252 file; both read like the
    labeling notebook reads them, and a file that is neither names itself."""
    import pandas as pd
    from observer_eval.io.tables import read_csv
    df = pd.DataFrame({"Timestamp": ["[00:01]"], "Speaker": ["Doctor"], "Transcript": ["café visit"]})
    x = tmp_path / "7.csv"
    df.to_excel(x, index=False)                    # written as a workbook under a .csv name
    r = read_csv(x)
    assert r.attrs["read_as"] == "xlsx" and r.loc[0, "Transcript"] == "café visit"
    w = tmp_path / "8.csv"
    w.write_bytes("Timestamp,Speaker,Transcript\n[00:01],Doctor,caf\xe9 visit\n".encode("cp1252"))
    r = read_csv(w)
    assert r.attrs["read_as"] == "cp1252" and r.loc[0, "Transcript"] == "café visit"
    u = tmp_path / "9.csv"
    u.write_text("a,b\n1,2\n", encoding="utf-8")
    assert read_csv(u).attrs["read_as"] == "csv"
