"""Pre-run checks, labeling notebook logic, vocabulary parsers and the privacy guard (brief steps 1, 5, 6, 14)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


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


def _run_notebook(tmp_path, fx_env, answer, workers=4):
    """Execute labeling/llm_labeler.py as Databricks would, with stand-ins for dbutils, spark, display and the
    OpenAI client (nothing is sent anywhere). `answer(visit_id, item_ids)` returns the model's text."""
    import json as _json
    import re as _re
    import runpy
    import shutil
    import sys
    import types
    from unittest import mock

    data = ROOT / "tests" / "fixtures" / "data"
    work = tmp_path / "upload"
    work.mkdir()
    shutil.copy(data / "queries_original.csv", work / "queries_original.csv")
    widgets = {"QUERIES_CSV": str(work / "queries_original.csv"), "TABLES_DIR": str(data / "Tables"),
               "TRANS_DIR": str(data / "Transcripts"),
               "DICTIONARY_PATH": str(data / "dictionary" / "observer_data_dic_tables_and_cols.xlsx"),
               "REPO_DIR": str(ROOT)}
    dbutils = mock.MagicMock()
    dbutils.widgets.get.side_effect = lambda k: widgets[k]
    sent = []

    class Completions:
        def create(self, model, max_tokens, messages, **kw):
            user = messages[-1]["content"]
            vid = int(_re.match(r"Visit (\d+):", user).group(1))
            ids = [ln.split("\t")[0] for ln in user.split("Queries (id, text):\n", 1)[1].splitlines() if "\t" in ln]
            sent.append((vid, user))
            msg = types.SimpleNamespace(content=answer(vid, ids))
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")],
                                         usage=types.SimpleNamespace(prompt_tokens=len(user) // 4,
                                                                     completion_tokens=20))

    class OpenAI:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=Completions())

    fake_openai = types.ModuleType("openai")
    fake_openai.OpenAI, fake_openai.BadRequestError = OpenAI, type("BadRequestError", (Exception,), {})
    spark = mock.MagicMock()
    spark.conf.get.return_value = "example.invalid"
    with mock.patch.dict(sys.modules, {"openai": fake_openai}):
        g = runpy.run_path(str(ROOT / "labeling" / "llm_labeler.py"),
                           init_globals={"dbutils": dbutils, "spark": spark, "display": lambda *a, **k: None})
    return work, sent, g


def _labels_json(vid, ids):
    import json as _json
    return _json.dumps({"labels": [{"id": i, "label": [1, 0, -1][(vid + k) % 3]} for k, i in enumerate(ids)]})


def test_labeling_notebook_end_to_end(cfg, fx_env, tmp_path):
    """Rachel's notebook + the dictionary step, run on the fixtures: the label file and usage log it writes load
    in the pipeline, and every call carries the dictionary labels."""
    import json as _json
    import pandas as pd
    from observer_eval.io.labels import load_labels, usage_tokens
    from observer_eval.io.queries import load_queries
    work, sent, g = _run_notebook(tmp_path, fx_env, _labels_json)
    assert sorted(v for v, _ in sent) == [1, 2, 3, 4, 5, 6]          # one call per visit
    out = work / "query_visit_labels.csv"
    df = pd.read_csv(out)
    assert list(df.columns)[:2] == ["query_id", "topic_id"] and df.shape[0] == 20
    labels = load_labels(cfg, load_queries(cfg), path=out)              # the pipeline reads it as is
    assert len(labels) == 20 and all(len(v) == 6 for v in labels.values())
    by_topic = df.groupby("topic_id")[[f"visit_{i}" for i in range(1, 7)]].nunique()
    assert (by_topic.to_numpy() == 1).all()                              # the five wordings share labels
    usage = _json.loads((work / "llm_label_usage.json").read_text())
    assert len(usage) == 6 and all(usage_tokens(u)[0] for u in usage.values())
    payload = dict(sent)[1]
    assert "visit_related_2 (During your most recent visit" in payload    # survey question text
    assert "(clinic)" in payload or "(selected)" in payload               # answer labels
    assert "gender_concept_name" in payload and '<table name="labs.csv">' in payload
    assert "audit_logs" not in payload and "observation.csv" not in payload
    assert "person_display_id" not in payload


def test_labeling_notebook_refuses_incomplete(fx_env, tmp_path):
    """An answer that misses a topic is retried and then fails: no label file is written."""
    import json as _json

    def partial(vid, ids):
        return _json.dumps({"labels": [{"id": i, "label": 0} for i in ids[:-1]]}) if vid == 3 else \
            _labels_json(vid, ids)
    with pytest.raises(RuntimeError, match="no labels"):
        _run_notebook(tmp_path, fx_env, partial)
    assert not (tmp_path / "upload" / "query_visit_labels.csv").exists()


def test_labeler_and_models_see_the_same_labels(corpus, fx_env, tmp_path):
    """Masterplan 2.1 parity: every survey header and coded value the labeler sends appears in the models' text."""
    work, sent, g = _run_notebook(tmp_path, fx_env, _labels_json)
    b, _ = corpus
    payload = dict(sent)[1]
    text = "\n".join("\n".join(map(str, s.lines)) for s in b.document(1).sources)
    for col in g["tables"]["patient_survey.csv"][1].columns:
        if col not in b.bare:
            assert col in text, col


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
