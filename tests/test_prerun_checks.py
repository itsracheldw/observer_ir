"""Pre-run checks (protocol 2.3, 2.4, section 7): label checks, label profile, evidence-check word filter.

Made-up query and label files with placeholder text only.
"""
import csv
import importlib.util
from pathlib import Path

from pipeline import config
from pipeline.queries import Query

ROOT = Path(__file__).resolve().parent.parent


def load_prerun():
    spec = importlib.util.spec_from_file_location("prerun_checks", ROOT / "scripts" / "prerun_checks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_files(tmp_path, change=None):
    """40 topics x 5 wordings; topic k is relevant to visits 1..(k mod 3), so some topics have 0 or 1 relevant."""
    head = ["query_id", "topic_id", "query"]
    qrows, lrows = [], []
    for k in range(40):
        for w in range(5):
            row = [f"T{k:02d}_{w}", f"T{k:02d}", f"placeholder {k} {w}"]
            labels = ["1" if v <= k % 3 else "0" for v in range(1, config.N_VISITS + 1)]
            qrows.append(row)
            lrows.append(row + labels)
    if change:
        change(lrows)
    q, lab = tmp_path / "queries.csv", tmp_path / "labels.csv"
    for path, h, rows in ((q, head, qrows), (lab, head + [f"visit_{v}" for v in range(1, config.N_VISITS + 1)], lrows)):
        with open(path, "w", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerows([h] + rows)
    return q, lab


def run_label_checks(tmp_path, monkeypatch, change=None):
    pr = load_prerun()
    q, lab = write_files(tmp_path, change)
    monkeypatch.setattr(config, "QUERIES_CSV", q)
    monkeypatch.setattr(config, "LABELS_CSV", lab)
    out = {}
    pr.label_checks(out)
    return pr, out


def test_label_checks_pass_and_profile(tmp_path, monkeypatch):
    pr, out = run_label_checks(tmp_path, monkeypatch)
    assert pr.problems == []
    assert out["label_profile"]["T01"] == {"relevant": 1, "not_relevant": config.N_VISITS - 1, "unsure": 0}
    assert out["topics_zero_relevant"] == [f"T{k:02d}" for k in range(0, 40, 3)]
    assert out["topics_one_relevant"] == [f"T{k:02d}" for k in range(1, 40, 3)]


def test_label_checks_catch_bad_cells_and_wordings_that_differ(tmp_path, monkeypatch):
    def spoil(rows):
        rows[0][3] = "2"            # T00 wording 0, visit_1: not 1, 0 or -1
        rows[6][4] = "1"            # T01 wording 1 differs from T01's other wordings
    pr, _ = run_label_checks(tmp_path, monkeypatch, spoil)
    assert any("cells not 1, 0 or -1: 1" in p for p in pr.problems)
    assert any("different labels" in p and "T00" in p and "T01" in p for p in pr.problems)


def test_evidence_words_leave_out_common_words():
    pr = load_prerun()
    visit_terms = {1: {"zork", "blip"}, 2: {"zork"}, 3: {"zork", "quux"}}
    queries = [Query("T1_0", "T1", "", "", "clinical", "zork blip")]
    assert pr.topic_terms(queries, visit_terms) == {"T1": {"blip"}}     # zork is in 3 of 3 visits


def test_main_runs_on_toy_data(toy_data, tmp_path, monkeypatch, capsys):
    import json
    import sys

    import pytest
    pr = load_prerun()
    monkeypatch.setattr(config, "TABLES_DIR", toy_data[0])
    monkeypatch.setattr(config, "TRANSCRIPTS_DIR", toy_data[1])
    monkeypatch.setattr(config, "LABELS_CSV", tmp_path / "no_labels.csv")
    monkeypatch.setattr(config, "LABEL_USAGE_JSON", tmp_path / "no_usage.json")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(config, "CHECKS_DIR", tmp_path / "checks")
    monkeypatch.setattr(config, "LABEL_REPORTS_DIR", tmp_path / "labels")
    monkeypatch.setattr(sys, "argv", ["prerun_checks.py", "--no-tests", "--no-token-check"])
    with pytest.raises(SystemExit) as e:
        pr.main()
    assert e.value.code == 1                       # 2 visits, no labels, token check not run yet
    out = json.loads((tmp_path / "checks" / "prerun.json").read_text(encoding="utf-8"))
    assert out["column_check"] == {"pass": True, "missing": {}} and out["token_check"] is None
    assert out["visits_without_note"] == []        # reported, not a failure (protocol 2.1)
    assert out["same_copy_check"] is None and out["unit_tests_passed"] is None
    assert out["labeling_max_input_tokens"] is None and out["passages_total"] >= 2
    assert out["label_checks"] == {"label_file": False} and len(out["problems"]) == 3
    profile = json.loads((tmp_path / "checks" / "data_profile.json").read_text(encoding="utf-8"))
    assert profile["n_visits"] == 2 and profile["n_patients"] == 2
    assert profile["pct_visits_with_coded_diagnoses"] == 50.0 and profile["pct_visits_with_note"] == 100.0
    assert profile["visits_with_labs"] == 2 and "labs.csv" in profile["tables_used"]
    printed = capsys.readouterr().out
    assert "token check not run" in printed and "free answer words" not in printed   # no record text printed


def test_evidence_split_text_only_and_structured(tmp_path, monkeypatch):
    from pipeline.data import Corpus, Source
    pr = load_prerun()
    monkeypatch.setattr(config, "CHECKS_DIR", tmp_path)
    docs = {1: [Source("note", "note 1", "zork"), Source("structured", "structured", "blip")],   # text only
            2: [Source("structured", "structured", "zork")],                                     # structured
            3: [Source("patient_survey", "patient_survey", "zork")],                             # survey only
            4: [Source("transcript", "transcript", "quux")],                                     # no topic word
            5: [Source("transcript", "transcript", "quux")], 6: [Source("transcript", "transcript", "quux")]}
    corpus = Corpus(visits=[1, 2, 3, 4, 5, 6], docs=docs, fingerprint="x")
    labels = ({"T1": ("1", "1", "1", "1", "0", "0")}, [f"visit_{v}" for v in range(1, 7)])
    out = {}
    pr.evidence_check(corpus, labels, out, queries=[Query("T1_0", "T1", "", "", "clinical", "zork")])
    rows = list(csv.reader(open(tmp_path / "evidence_sources.csv", encoding="utf-8")))
    assert rows[1] == ["T1", "4", "1", "1", "1"] and out["evidence_no_term_visits"] == {"T1": [4]}


def test_count_rows_differences(tmp_path):
    pr = load_prerun()
    cr = pr.count_rows_module()
    head = ["kind", "table", "visit", "count"]
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    for path, rows in ((a, [["table_rows", "x.csv", "1", "2"], ["visits", "", "", "2"]]),
                       (b, [["table_rows", "x.csv", "1", "3"], ["visits", "", "", "2"]])):
        with open(path, "w", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerows([head] + rows)
    n, diff = cr.differences(a, b)
    assert n == 2 and diff == [{"kind": "table_rows", "table": "x.csv", "visit": "1", "a": "2", "b": "3"}]


def test_repeat_agreement_writes_json(tmp_path):
    import json
    spec = importlib.util.spec_from_file_location("agree", ROOT / "eval" / "label_repeat_agreement.py")
    agree = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agree)
    head = ["query_id", "topic_id", "visit_1", "visit_2"]
    m, r = tmp_path / "m.csv", tmp_path / "r.csv"
    for path, rows in ((m, [["A_0", "A", "1", "0"], ["B_0", "B", "0", "-1"]]),
                       (r, [["A_0", "A", "1", "0"], ["B_0", "B", "1", "-1"]])):
        with open(path, "w", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerows([head] + rows)
    res = agree.main(m, r, tmp_path / "out" / "agree.json")
    saved = json.loads((tmp_path / "out" / "agree.json").read_text(encoding="utf-8"))
    assert saved == res and res["n_labels"] == 4 and res["pct_agreement"] == 75.0
    assert res["positive_agreement"] == 0.5 and res["confusion_3x3"]["main_0"]["repeat_1"] == 1
