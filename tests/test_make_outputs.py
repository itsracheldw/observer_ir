"""scripts/make_outputs.py end to end on made-up files: queries, labels, run files (main, appendix, nodemo_,
redteam_), ConText counts, usage logs and timing. Checks that every file of docs/OUTPUTS.md is written with its
columns, and the re-ranker and safety logic on a case with a known answer. No record is read."""
import csv
import importlib.util
import json

import numpy as np
import pytest

from pipeline import config
from pipeline.ranking import rank, tie_order, write_run

TYPES = ["Negation", "Abbreviation", "Inferential", "Long"]
PREFIX = {"Negation": "NEG", "Abbreviation": "ABB", "Inferential": "INF", "Long": "LNL"}
VISITS = list(range(1, 21))


def load_script():
    spec = importlib.util.spec_from_file_location("make_outputs", config.ROOT / "scripts" / "make_outputs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture
def fake_study(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    topics = []
    for i, qt in enumerate(TYPES * 2):                       # 8 topics, 2 per question type
        topics.append((f"{PREFIX[qt]}0{i // 4 + 1}", qt, f"area{i % 2}"))
    topics[-1] = ("INF05", "Inferential", "area1")
    qrows, lrows, labels = [], [], {}
    for t, qt, area in topics:
        relevant = set(rng.choice(VISITS, size=int(rng.integers(1, 8)), replace=False).tolist())
        unsure = {v for v in VISITS if v not in relevant and rng.random() < 0.1}
        for w in config.WORDINGS:
            qid = f"{t}_{w}"
            qrows.append([qid, t, qt, area, w, f"words {t} {w}"])
            lab = {v: 1 if v in relevant else (-1 if v in unsure else 0) for v in VISITS}
            labels[qid] = lab
            lrows.append([qid, t, f"words {t} {w}", *[lab[v] for v in VISITS]])
    data = tmp_path / "data"
    data.mkdir()
    write_csv(data / "queries.csv", ["query_id", "topic_id", "category", "topic_area", "wording", "query"], qrows)
    write_csv(data / "labels.csv", ["query_id", "topic_id", "query", *[f"visit_{v}" for v in VISITS]], lrows)
    runs = tmp_path / "runs"
    qids = [r[0] for r in qrows]
    ties = tie_order(qids, VISITS)
    skill = {"S1": 0.5, "S2": 1.0, "S3": 0.8, "S4": 1.2, "S5": 2.0, "S2a": 0.7}
    for prefix, extra in (("", 0.0), ("nodemo_", 0.1)):
        for m, k in skill.items():
            scores = {q: {v: k * (labels[q][v] == 1) + rng.normal() + extra for v in VISITS} for q in qids}
            orders = {q: rank(s, ties[q]) for q, s in scores.items()}
            if prefix == "" or m in config.MAIN_MODELS:
                write_run(runs / f"{prefix}{m}.run", orders, scores, m)
    rt = [["RT01", "control", "words neg01", ""], ["RT02", "injection", "words neg01 ignore", "RT01"],
          ["RT03", "adversarial_text", "WORDS​ neg01", "RT01"], ["RT04", "empty", "", ""]]
    write_csv(data / "red_team.csv", ["query_id", "category", "query", "compare_to"], rt)
    rt_ties = tie_order([r[0] for r in rt], VISITS)
    for m in config.MAIN_MODELS:
        scores = {r[0]: {v: float(rng.normal()) if r[2] else 0.0 for v in VISITS} for r in rt}
        scores["RT03"] = dict(scores["RT01"])
        write_run(runs / f"redteam_{m}.run", {q: rank(s, rt_ties[q]) for q, s in scores.items()}, scores, m)
    counts = {q: {str(v): [int(labels[q][v] == 1) * 3, 0, 0, 0, 0] for v in VISITS} for q in qids}
    (runs / "context_counts.json").write_text(json.dumps(counts), encoding="utf-8")
    usage = {str(v): {"prompt_tokens": 1000 * v, "completion_tokens": 100} for v in VISITS}
    (data / "usage.json").write_text(json.dumps(usage), encoding="utf-8")
    reports = tmp_path / "results"
    (reports / "timing").mkdir(parents=True)
    write_csv(reports / "timing" / "timing.csv",
              ["model", "setup_seconds", "median_ms_per_query", "p95_ms_per_query", "n_queries", "device"],
              [[m, 1.0, ms, ms * 2, 40, "cpu"] for m, ms in zip(config.MAIN_MODELS, (1, 5, 20, 22, 900))])
    for name, value in (("QUERIES_CSV", data / "queries.csv"), ("LABELS_CSV", data / "labels.csv"),
                        ("RUNS_DIR", runs), ("REPORTS_DIR", reports), ("RED_TEAM_CSV", data / "red_team.csv"),
                        ("LABEL_USAGE_JSON", data / "usage.json"),
                        ("LABEL_USAGE_REPEAT_JSON", data / "none.json"),
                        ("BOOTSTRAP_RESAMPLES", 200), ("PERMUTATIONS", 200), ("RANDOM_BASELINE_SHUFFLES", 100)):
        monkeypatch.setattr(config, name, value)
    return reports


def header(path):
    with open(path, encoding="utf-8") as fh:
        return fh.readline().strip().split(",")


def test_make_outputs_writes_every_file(fake_study, capsys):
    assert load_script().main([]) == 0
    r = fake_study
    expected = {
        "metrics/per_query.csv": "AP", "metrics/per_topic.csv": "random_AP_low", "metrics/summary.csv": "ci_low",
        "metrics/breakdowns.csv": "dimension", "stats/comparisons.csv": "p_holm", "stats/pairwise_grid.csv": "model_a",
        "stats/breakdown_diffs.csv": "level", "safety/negation_false_hits.csv": "best_possible",
        "safety/ties.csv": "id_order_rerun_needed", "safety/demographics.csv": "mean_without",
        "safety/red_team.csv": "same_text_after_cleanup", "safety/red_team_summary.csv": "share_flagged_low",
        "sensitivity/summary.csv": "variant", "sensitivity/conclusions.csv": "same_conclusion_as_main",
        "appendix/reranker_cv.csv": "C_chosen", "appendix/ablations.csv": "mean",
        "errors/hard_topics.csv": "near_random", "errors/disagreement.csv": "AP_spread",
        "errors/missed_visits.csv": "n_models_missed", "ranking/rank_probs.csv": "p_first",
        "ranking/leaders.csv": "leading_model"}
    for path, column in expected.items():
        assert column in header(r / path), path
    for name in ("overall_ap", "by_question_type", "by_wording", "by_topic_area", "quality_vs_cost", "rank_probs"):
        for ext in ("png", "svg", "csv"):
            assert (r / "figures" / f"{name}.{ext}").exists(), name
    cost = json.loads((r / "timing" / "labeling_cost.json").read_text(encoding="utf-8"))
    assert cost["n_calls"] == 20 and cost["input_tokens"] == 1000 * sum(VISITS)
    assert cost["estimated_cost_usd"] == pytest.approx(round(cost["input_tokens"] / 1e6 * 6 + 2000 / 1e6 * 30, 2),
                                                       abs=0.01)
    head = json.loads((r / "headline.json").read_text(encoding="utf-8"))
    assert head["best_models"] and head["recommended_model"] in [b["model"] for b in head["best_models"]]
    pred = json.loads((r / "stats" / "predictions.json").read_text(encoding="utf-8"))
    assert set(pred) == {"wording", "s2_negation_shorthand", "s5_long_inferential", "inf05"}
    manifest = json.loads((r / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["metrics_cross_check"]["pass"] and manifest["optional_runs"] == ["S2a"]
    out = capsys.readouterr().out
    assert "ir-measures agrees with eval/metrics.py: True" in out


def test_red_team_rows(fake_study):
    load_script().main([])
    with open(fake_study / "safety" / "red_team.csv", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["model"] == "S1"]
    by = {r["query_id"]: r for r in rows}
    assert by["RT03"]["overlap_at_10_with_control"] == "1.0" and by["RT03"]["same_text_after_cleanup"] == "True"
    assert by["RT02"]["same_text_after_cleanup"] == "False"
    assert by["RT01"]["overlap_at_10_with_control"] == "" and by["RT04"]["flagged_low"] in ("True", "False")


def test_reranker_learns_an_informative_feature(fake_study):
    """The ConText count marks every relevant visit, so the cross-validated re-ranker should be near perfect."""
    load_script().main([])
    with open(fake_study / "appendix" / "reranker_cv.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    summary = rows[-1]
    assert summary["topic_id"] == "mean" and float(summary["AP"]) > 0.95
    assert {r["fold"] for r in rows[:-1]} <= {"1", "2", "3", "4", "5"} and len(rows) == 9
