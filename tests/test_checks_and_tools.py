"""Pre-run checks, labeling notebook logic, vocabulary parsers and the privacy guard (brief steps 1, 5, 6, 14)."""
import json

import pytest


def test_prechecks_on_fixtures(cfg):
    from observer_eval.prechecks import run_all
    res = run_all(cfg, log=lambda m: None)
    assert all(v.get("ok") is not False for v in res.values()), {k: v for k, v in res.items() if v.get("ok") is False}
    assert res["same_copy_counts"]["visits_without_note"] == [4]
    assert res["label_profile"]["topics_one_relevant"] == ["ABB01", "INF01", "NEG01"]
    assert res["data_profile"]["n_patients"] == 5
    assert res["column_check"]["missing_from_models_text"] == []
    assert 0 <= res["evidence_source"]["pct_relevant_text_only"] <= 100


def test_compare_copies_detects_differences():
    from observer_eval.prechecks import compare_copies
    a = {"visit_ids": [1, 2], "lab_rows_per_visit_after_window": {"1": 3, "2": 0},
         "transcript_rows_per_visit": {"1": 5, "2": 4}, "rows_per_table_per_visit": {"note": {"1": 1, "2": 0}}}
    b = json.loads(json.dumps(a))
    assert compare_copies(a, b)["same"]
    b["rows_per_table_per_visit"]["note"]["2"] = 1
    b["visit_ids"] = [1, 2, 3]
    r = compare_copies(a, b)
    assert not r["same"] and {d["what"] for d in r["differences"]} >= {"visit IDs", "rows in note"}


def test_repeat_agreement_math(cfg):
    from observer_eval.prechecks import label_repeat_agreement
    r = label_repeat_agreement(cfg)
    t = r["table_rows_main_cols_repeat_order_-1_0_1"]
    a = t[2][2]
    bc = sum(t[2]) - a + sum(row[2] for row in t) - a
    assert r["positive_specific_agreement"] == pytest.approx(2 * a / (2 * a + bc))
    assert r["n_labels"] == sum(map(sum, t))


def test_labeling_parse_and_dry_run(cfg, corpus, tmp_path):
    from observer_eval.io.queries import load_queries
    from observer_eval.labeling.run import FakeModel, label_visits, parse_answer
    assert parse_answer('noise {"A": 1, "B": -1} end', ["A", "B"]) == {"A": 1, "B": -1}
    assert parse_answer('{"A": 1}', ["A", "B"]) is None                       # a missing topic -> retry
    assert parse_answer('{"A": 2, "B": 0}', ["A", "B"]) is None
    assert parse_answer("not json", ["A"]) is None
    b, _ = corpus
    from observer_eval.io.transcripts import load_transcripts
    tr, _ = load_transcripts(cfg)
    qs = load_queries(cfg)
    res = label_visits(b, tr, qs, "Label.", FakeModel([q.topic_id for q in qs if q.wording == "clinical"]),
                       tmp_path / "cache", tmp_path / "out", log=lambda m: None)
    assert res["ok"]
    import pandas as pd
    df = pd.read_csv(tmp_path / "out" / "query_visit_labels.csv")
    assert len(df) == 20 and list(df.columns)[1:] == [f"visit_{i}" for i in range(1, 7)]
    assert set(df.iloc[:, 1:].to_numpy().ravel()) <= {1, 0, -1}
    bad = label_visits(b, tr, qs, "Label.", lambda p: ("garbage", {}), tmp_path / "c2", tmp_path / "o2",
                       max_retries=1, log=lambda m: None)
    assert not bad["ok"] and not (tmp_path / "o2" / "query_visit_labels.csv").exists()


def test_labeler_sees_the_same_fields(corpus):
    from observer_eval.labeling.run import build_payload
    b, _ = corpus
    payload = build_payload(b, 1, None)
    assert "gender_concept_name" in payload and "visit_related_2 (During your most recent visit" in payload
    assert "forbiddenmarker" not in payload and "### Table: labs" in payload


def test_vocab_parsers():
    import update_vocab as uv
    meta = b"GroupID|SF|LF|Source\n1|HTN|hypertension|x\n2|CP|chest pain|y\n3|ZZ|zebra zone|z\n"
    out = uv.parse_metainventory(meta, {"htn", "chest pain"})
    assert out == {"cp": ["chest pain"], "htn": ["hypertension"]}
    hp = {"graphs": [{"meta": {"version": "v1"}, "nodes": [
        {"id": "http://purl.obolibrary.org/obo/HP_0100749", "lbl": "Chest pain", "meta": {"synonyms": [
            {"pred": "hasExactSynonym", "val": "Thoracic pain"},
            {"pred": "hasRelatedSynonym", "val": "Pain in the chest", "synonymType": "http://purl.obolibrary.org/obo/hp#layperson"},
            {"pred": "hasBroadSynonym", "val": "Pain"}]}},
        {"id": "http://purl.obolibrary.org/obo/UBERON_1", "lbl": "chest"}]}]}
    groups, ver = uv.parse_hpo(json.dumps(hp).encode(), {"chest pain"})
    assert ver == "v1" and groups == [["chest pain", "pain in the chest", "thoracic pain"]]


def test_check_no_notes(tmp_path, monkeypatch):
    import check_no_notes as c
    assert c.main(["data/Tables/note.csv"]) == 1
    assert c.main(["data/Tables/README.md"]) == 0
    p = c.ROOT / "results" / "_tmp_test.csv"
    p.write_text("a,b\n1," + " ".join(["word"] * 25) + "\n")
    try:
        assert c.main(["results/_tmp_test.csv"]) == 1
        p.write_text("model,AP\nS1,0.5\n")
        assert c.main(["results/_tmp_test.csv"]) == 0
    finally:
        p.unlink()


def test_config_env_overrides(monkeypatch, tmp_path):
    from observer_eval.config import load_config
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path))
    monkeypatch.setenv("OBSERVER_DEVICE", "cpu")
    c = load_config()
    assert str(c.paths.results_root) == str(tmp_path) and c.runs.device == "cpu"
    assert str(c.paths.cache_dir).startswith(str(tmp_path))
