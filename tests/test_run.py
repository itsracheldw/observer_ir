"""The run command (pipeline/run.py) on the toy corpus: S1 and S4 real, S3 and S5 made up. No model is downloaded."""
import json

import numpy as np
import pytest

from pipeline import run
from pipeline.data import load_corpus
from pipeline.models import neural
from pipeline.passages import build_passages
from pipeline.ranking import read_run, tie_order

QUERIES = [("Q1", "progress words"), ("Q2", "only line"), ("Q3", "")]      # Q3: an empty query must not fail


class LetterEncoder:
    def encode(self, texts):
        rows = np.array([[t.count(c) for c in "aeiou"] for t in texts], dtype=np.float32) + 1e-3
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


class CountingScorer:
    """A made-up cross-encoder: score = number of query words in the passage."""

    def __init__(self):
        self.calls = 0

    def __call__(self, query, texts):
        self.calls += 1
        words = set(query.split())
        return [sum(w in words for w in t.split()) for t in texts]


@pytest.fixture
def toy_run(toy_data, tmp_path):
    corpus = load_corpus(*toy_data)
    passages, _ = build_passages(corpus)
    ties = tie_order([q for q, _ in QUERIES], corpus.visits)
    scorer = CountingScorer()
    factories = {"S3": lambda ps: neural.DenseRetriever(ps, encoder=LetterEncoder(), cache_dir=tmp_path,
                                                        fingerprint="f" * 64),
                 "S5": lambda: scorer}
    scorers = run.Scorers(passages, "f" * 64, cache_dir=tmp_path, factories=factories)
    return corpus, passages, ties, scorers, scorer, factories, tmp_path


def test_resolve_adds_dependencies_once_in_order():
    assert run.resolve(["S5"]) == ["S1", "S3", "S4", "S5"]
    assert run.resolve(["S4b", "S1"]) == ["S2", "S3", "S4b", "S1"]
    with pytest.raises(ValueError):
        run.resolve(["S9"])


def test_every_query_ranks_every_visit_and_times_add_up(toy_run):
    corpus, passages, ties, scorers, _, _, _ = toy_run
    orders, scores, seconds = run.rank_queries(["S5"], QUERIES, passages, corpus.visits, ties, scorers,
                                               progress=lambda s: None)
    assert set(orders) == {"S1", "S3", "S4", "S5"}
    for m in orders:
        for q, _ in QUERIES:
            assert sorted(orders[m][q]) == corpus.visits and set(scores[m][q]) == set(corpus.visits)
    for q, _ in QUERIES:
        assert seconds["S4"][q] >= seconds["S1"][q] + seconds["S3"][q]
        assert seconds["S5"][q] >= seconds["S4"][q]
    # the empty query scores every visit 0 under S1, so its order is exactly the shared random order
    assert orders["S1"]["Q3"] == sorted(corpus.visits, key=lambda v: ties["Q3"][v])
    assert orders["S1"]["Q1"][0] == 1            # "progress words" is in visit 1's note


def test_cross_encoder_cache_resumes_with_the_same_scores_and_times(toy_run):
    corpus, passages, ties, scorers, scorer, factories, tmp_path = toy_run
    _, first, t1 = run.rank_queries(["S5"], QUERIES, passages, corpus.visits, ties, scorers, progress=lambda s: None)
    calls = scorer.calls
    again = run.Scorers(passages, "f" * 64, cache_dir=tmp_path, factories=factories)
    _, second, t2 = run.rank_queries(["S5"], QUERIES, passages, corpus.visits, ties, again, progress=lambda s: None)
    assert scorer.calls == calls                                 # nothing rescored: every query came from the cache
    assert second["S5"] == first["S5"]
    for q, _ in QUERIES:                                          # recorded scoring time reused (S4's part is re-run)
        assert t2["S5"][q] - t2["S4"][q] == pytest.approx(t1["S5"][q] - t1["S4"][q], abs=0.01)
    assert again.setup["S3"] == pytest.approx(scorers.setup["S3"])   # the embedding time kept with the cache


def test_outputs_round_trip(toy_run):
    corpus, passages, ties, scorers, _, _, tmp_path = toy_run
    orders, scores, seconds = run.rank_queries(["S4"], QUERIES, passages, corpus.visits, ties, scorers,
                                               progress=lambda s: None)
    run.write_runs(tmp_path / "runs", orders, scores)
    back, back_scores = read_run(tmp_path / "runs" / "S4.run")
    assert back == orders["S4"]
    path = run.write_timing(tmp_path / "runs", tmp_path, seconds, scorers.setup, "cpu")
    rows = path.read_text(encoding="utf-8").splitlines()
    assert rows[0] == "model,setup_seconds,median_ms_per_query,p95_ms_per_query,n_queries,device"
    assert {r.split(",")[0] for r in rows[1:]} == {"S1", "S3", "S4"}
    s4 = next(r for r in rows[1:] if r.startswith("S4,")).split(",")
    assert float(s4[1]) == pytest.approx(round(scorers.setup["S1"] + scorers.setup["S3"], 3), abs=0.002)


def test_manifest_merges_fields(tmp_path):
    run.update_manifest(tmp_path, {"a": 1, "b": 2})
    run.update_manifest(tmp_path, {"b": 3})
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8")) == {"a": 1, "b": 3}


def test_red_team_loader_cleans_queries(tmp_path):
    path = tmp_path / "rt.csv"
    path.write_text("query_id,category,query,compare_to\nR1,empty,,\nR2,control,ＡＢＣ  x,\n", encoding="utf-8")
    assert run.load_red_team(path) == [("R1", ""), ("R2", "abc x")]
    assert run.load_red_team(tmp_path / "missing.csv") == []
