"""Scoring and statistics (eval/scoring.py, eval/stats.py) on made-up labels and runs: 6 topics x 5 wordings,
12 visits. No record is read."""
import csv
import json

import numpy as np
import pytest

from eval import scoring, stats
from pipeline import config
from pipeline.queries import Query
from pipeline.ranking import write_run

VISITS = list(range(1, 13))
TOPICS = {"NEG01": [1, 2], "ABB01": [3], "LNL01": [4, 5, 6], "INF05": [7], "MED01": [8, 9], "ZER01": []}
UNSURE = {"NEG01": [12], "MED01": [11]}


def make_queries():
    qs = []
    for t in TOPICS:
        for w in config.WORDINGS:
            qs.append(Query(f"{t}_{w}", t, t[:3].title(), "area" + str(len(t) % 2), w, f"{t} {w}"))
    return qs


def make_labels(qs):
    labels = {}
    for q in qs:
        lab = {v: 0 for v in VISITS}
        lab.update({v: 1 for v in TOPICS[q.topic_id]})
        lab.update({v: -1 for v in UNSURE.get(q.topic_id, [])})
        labels[q.query_id] = lab
    return labels


def perfect(q, labels):
    lab = labels[q.query_id]
    return sorted(VISITS, key=lambda v: (-(lab[v] == 1), v))


def worst(q, labels):
    return list(reversed(perfect(q, labels)))


@pytest.fixture
def scored(tmp_path):
    qs = make_queries()
    labels = make_labels(qs)
    runs_dir = tmp_path / "runs"
    makers = {"S1": worst, "S2": perfect, "S3": worst, "S4": perfect, "S5": perfect}
    for model, make in makers.items():
        orders = {q.query_id: make(q, labels) for q in qs}
        scores = {qid: {v: float(len(o) - i) for i, v in enumerate(o)} for qid, o in orders.items()}
        write_run(runs_dir / f"{model}.run", orders, scores, model)
    random = scoring.random_baseline(qs, labels, shuffles=200, exclude=scoring.excluded_topics(qs, labels))
    q_rows, t_rows, random, exclude, runs = scoring.score_all(list(makers), qs, labels, runs_dir=runs_dir,
                                                              out_dir=tmp_path / "metrics", random=random)
    return qs, labels, q_rows, t_rows, random, exclude, runs, tmp_path


def test_label_file_round_trip(tmp_path):
    path = tmp_path / "labels.csv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["query_id", "topic_id", "query", "visit_1", "visit_2"])
        w.writerow(["Q1", "T1", "text", "1", "-1"])
    assert scoring.load_labels(path) == {"Q1": {1: 1, 2: -1}}


def test_zero_relevant_topic_is_excluded_and_unsure_dropped(scored):
    qs, labels, q_rows, t_rows, random, exclude, runs, _ = scored
    assert exclude == ["ZER01"] and "ZER01" not in random
    assert {r["topic_id"] for r in q_rows} == set(TOPICS) - {"ZER01"}
    s2 = [r for r in q_rows if r["model"] == "S2"]
    assert all(r["AP"] == 1.0 and r["R-prec"] == 1.0 for r in s2)            # perfect rankings
    s1_neg = next(r for r in q_rows if r["model"] == "S1" and r["query_id"] == "NEG01_clinical")
    # worst order, unsure visit 12 removed: 11 condensed visits, relevant at ranks 10 and 11
    assert s1_neg["AP"] == pytest.approx((1 / 10 + 2 / 11) / 2)
    assert len(q_rows) == 6 * 5 * 5 and len(t_rows) == 6 * 5      # (5 models + random) x 5 topics (x 5 wordings)


def test_random_baseline_is_reproducible_and_bounded(scored):
    qs, labels, *_ = scored
    exclude = scoring.excluded_topics(qs, labels)
    a = scoring.random_baseline(qs, labels, shuffles=200, exclude=exclude)
    b = scoring.random_baseline(qs, labels, shuffles=200, exclude=exclude)
    assert a == b
    for t, r in a.items():
        assert 0 < r["AP_low"] <= r["mean"]["AP"] <= r["AP_high"] <= 1
    # one relevant visit in 12: expected RR = mean over ranks of 1/rank
    assert a["ABB01"]["mean"]["RR"] == pytest.approx(np.mean([1 / k for k in range(1, 13)]), abs=0.05)


def test_ir_measures_agrees(scored):
    _, labels, *_, runs, _ = scored
    check = scoring.ir_measures_check(runs, labels)
    assert check["agree"], check
    assert check["n_model_queries"] == 5 * 25


def test_files_written(scored):
    tmp = scored[-1]
    head = (tmp / "metrics" / "per_query.csv").read_text(encoding="utf-8").splitlines()[0]
    assert head == "model,query_id,topic_id,wording,question_type,topic_area,AP,nDCG@10,R-prec,P@10,R@10,R@50,RR," \
                   "tie_in_top10"
    head = (tmp / "metrics" / "per_topic.csv").read_text(encoding="utf-8").splitlines()[0]
    assert head.endswith("RR,random_AP_low,random_AP_high")


def test_holm_and_sign_flip():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert stats.sign_flip_p(np.zeros(10), permutations=500) == 1.0
    p = stats.sign_flip_p(np.full(10, 0.3), permutations=2000)     # all 10 differences positive
    assert p < 0.01
    assert stats.wins_ties_losses([0.1, 0.0, -0.2, 0.3]) == (2, 1, 1)


def test_interval_contains_mean():
    v = np.array([0.1, 0.5, 0.9, 0.3])
    mean, lo, hi = stats.interval(v, stats.resamples(4, b=2000))
    assert mean == pytest.approx(0.45) and lo <= mean <= hi


def test_stats_tables_and_predictions(scored, monkeypatch):
    monkeypatch.setattr(config, "BOOTSTRAP_RESAMPLES", 300)
    monkeypatch.setattr(config, "PERMUTATIONS", 300)
    _, _, q_rows, _, random, _, _, tmp = scored
    ts, tables = stats.run_stats(q_rows, random, metrics_dir=tmp / "metrics", stats_dir=tmp / "stats")
    comp = [r for r in tables["comparisons"] if r["metric"] == "AP"]
    assert [r["id"] for r in comp] == ["C1", "C2", "C3", "C4", "C5"]
    c1 = comp[0]                                     # S2 perfect vs S1 worst: wins on every topic
    assert c1["mean_diff"] > 0 and c1["wins"] == 5 and c1["losses"] == 0
    c5 = comp[4]                                     # S5 = S4: no difference
    assert c5["mean_diff"] == 0 and c5["ties"] == 5 and c5["p_holm"] == 1.0 and not c5["significant"]
    assert {r["metric"] for r in tables["comparisons"]} == {"AP", "nDCG@10", "R-prec"}
    assert len(tables["pairwise_grid"]) == 10 * len(config.METRICS)
    pred = json.loads((tmp / "stats" / "predictions.json").read_text(encoding="utf-8"))
    assert pred["wording"]["held"] is False          # same score for every wording
    assert pred["s5_long_inferential"]["held"] is False
    assert pred["s2_negation_shorthand"]["topics"] == ["ABB01", "NEG01"]
    assert pred["inf05"]["near_random"]["S2"] is (random["INF05"]["AP_low"] <= 1.0 <= random["INF05"]["AP_high"])
    levels = {(r["dimension"], r["level"]) for r in tables["breakdowns"]}
    assert ("wording", "lay") in levels and ("question_type", "Neg") in levels
    for name in ("comparisons.csv", "pairwise_grid.csv", "breakdown_diffs.csv"):
        assert (tmp / "stats" / name).exists()


def test_a_model_with_missing_queries_is_left_out(scored):
    """A partial run (e.g. a leftover smoke-run file) must not reach a test: no NaN read as significant."""
    _, _, q_rows, _, _, _, _, _ = scored
    partial = [dict(r, model="S9") for r in q_rows if r["model"] == "S2" and r["topic_id"] != "NEG01"]
    ts = stats.TopicScores(q_rows + partial)
    assert "S9" not in ts.models and ts.incomplete == ["S9"]
    assert all(not np.isnan(r["mean"]) for r in stats.summary(ts, stats.resamples(len(ts.topics), b=50)))


def test_headline_compares_times_on_one_device_only():
    from eval import reports
    summary = [{"model": m, "metric": "AP", "mean": a, "ci_low": a - 0.1, "ci_high": a + 0.1}
               for m, a in (("S1", 0.3), ("S4", 0.5), ("S5", 0.52), ("random", 0.1))]
    ranks = [{"model": "S1", "rank_ci_low": 3}, {"model": "S4", "rank_ci_low": 1}, {"model": "S5", "rank_ci_low": 1}]
    timing = {"S1": {"device": "mps", "median_ms_per_query": "1", "setup_seconds": "1"},
              "S4": {"device": "mps", "median_ms_per_query": "900", "setup_seconds": "60"},
              "S5": {"device": "cuda: NVIDIA A10", "median_ms_per_query": "500", "setup_seconds": "20"}}
    head = reports.headline(summary, ranks, timing)
    assert head["recommended_model"] == "S4"                      # S5's GPU time is not compared with the Mac's
    assert head["leaders_timed_on_another_device"] == {"S5": "cuda: NVIDIA A10"}
