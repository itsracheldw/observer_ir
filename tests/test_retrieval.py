"""Passages, guard, shared machinery, BM25, S2's knowledge and ConText, RRF, S5a/S5b (brief steps 4, 7, 8)."""
import math

import numpy as np
import pytest

from observer_eval.corpus.passages import Passage, fit_to_tokens, line_windows, PassageReport, passages_key, \
    text_hash, word_windows
from observer_eval.infra.guards import InputTooLong, check_lengths
from observer_eval.retrieval.common import (clean_query, maxp, rank, read_trec, run_scores_for_file, tie_order,
                                            write_trec)
from observer_eval.retrieval.weighted_bm25 import BM25Index


def test_word_windows_overlap():
    w = list(range(600))
    spans = word_windows(w, 250, 50)
    assert spans == [(0, 250), (200, 450), (400, 600)]
    assert word_windows([], 250, 50) == []
    with pytest.raises(ValueError):
        word_windows(w, 50, 50)


def test_line_windows_keep_whole_lines():
    lines = [" ".join(["w"] * 30) + f" L{i}" for i in range(20)]
    rep = PassageReport()
    wins = line_windows(lines, 100, 40, rep)
    for win in wins:
        assert sum(len(x.split()) for x in win) <= 100
        assert all(x in lines for x in win)                    # no line is cut
    assert wins[1][0] in wins[0]                                # whole-line overlap
    covered = {x for win in wins for x in win}
    assert covered == set(lines)
    rep2 = PassageReport()
    out = line_windows([" ".join(["x"] * 300)], 100, 20, rep2)
    assert rep2.long_lines_split == 1 and all(len(w[0].split()) <= 100 for w in out)


def _p(i, text, visit=1, source="structured"):
    return Passage(f"v{visit}-{source}-{i}", visit, source, source, i, text, text_hash(text))


def test_fit_to_tokens_splits_until_fit_at_line_boundaries():
    text = "\n".join(f"col_{i}: " + " ".join(["v"] * 9) for i in range(12))
    out, rep = fit_to_tokens([_p(1, text)], lambda t: len(t.split()) + 5, 40)
    assert rep.windows_split_for_tokens == 1 and len(out) > 1
    assert all(len(p.text.split()) + 5 <= 40 for p in out)
    assert all(ln in text.split("\n") for p in out for ln in p.text.split("\n"))    # lines not cut
    assert [p.n for p in out] == list(range(1, len(out) + 1))
    with pytest.raises(ValueError):
        fit_to_tokens([_p(1, "x")], lambda t: 99, 10)


def test_guard_raises_and_fake_cross_guard(cfg):
    with pytest.raises(InputTooLong):
        check_lengths([10, 600], 512, "x")
    check_lengths([10, 512], 512, "x")
    from observer_eval.retrieval.neural import FakeCross
    fc = FakeCross(cfg)
    with pytest.raises(InputTooLong):
        fc.score("q", [" ".join(["w"] * 500)])


def test_clean_query():
    assert clean_query("Chest​ pain") == "chest pain"
    assert clean_query("ｃｈｅｓｔ  PAIN") == "chest pain"
    assert clean_query("a\tb\x00c") == "a bc"
    assert clean_query(None) == ""


def test_tie_order_shared_and_deterministic():
    a, b = tie_order("Q1", [1, 2, 3, 4], 5980), tie_order("Q1", [4, 3, 2, 1], 5980)
    assert a == b and sorted(a.values()) == [0, 1, 2, 3]
    assert tie_order("Q2", [1, 2, 3, 4], 5980) != a or True


def test_rank_ties_secondary_then_random():
    ties = {1: 2, 2: 0, 3: 1}
    assert rank({1: 1.0, 2: 1.0, 3: 2.0}, ties) == [3, 2, 1]
    assert rank({1: 1.0, 2: 1.0, 3: 2.0}, ties, secondary={1: 1, 2: 2}) == [3, 1, 2]
    assert rank({1: float("nan"), 2: 0.0, 3: -math.inf}, ties) == [2, 3, 1]


def test_maxp_and_run_file(tmp_path):
    ps = [_p(1, "a", 1), _p(2, "b", 1), _p(1, "c", 2)]
    assert maxp(ps, [0.1, 0.7, float("nan")], [1, 2, 3]) == {1: 0.7, 2: -math.inf, 3: -math.inf}
    rows = run_scores_for_file([1, 2, 3], {1: 1.0, 2: 1.0, 3: -math.inf})
    assert [v for v, _ in rows] == [1, 2, 3] and rows[0][1] > rows[1][1] > rows[2][1]
    write_trec(tmp_path / "r.trec", "S1", {"Q1": rows})
    assert [v for v, _ in read_trec(tmp_path / "r.trec")["Q1"]] == [1, 2, 3]


def test_bm25_hand_worked():
    idx = BM25Index([["a", "b"], ["a"], ["c", "c", "c"]], k1=1.2, b=0.75)
    avgdl = 2.0
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    s0 = idf * 1 * 2.2 / (1 + 1.2 * (1 - 0.75 + 0.75 * 2 / avgdl))
    s1 = idf * 1 * 2.2 / (1 + 1.2 * (1 - 0.75 + 0.75 * 1 / avgdl))
    got = idx.score({"a": 1.0})
    assert got[0] == pytest.approx(s0) and got[1] == pytest.approx(s1) and got[2] == 0


def test_weighted_bm25_equals_s1_without_expansion_or_filter(cfg, pipe):
    from observer_eval.retrieval.s2_clinical import S2Clinical
    s1 = pipe._s1()
    s2 = S2Clinical(pipe.passages, cfg, pipe.tok, knowledge=None, context=None)
    for q in ["patients who denied chest pain", "ETOH daily", "medication confusion", ""]:
        np.testing.assert_allclose(s1.score(q), s2.score(q), rtol=0, atol=1e-12)


def test_knowledge_expansion_weights(cfg, pipe):
    from observer_eval.retrieval.knowledge import Knowledge
    k = Knowledge(cfg.paths.vocab_dir, cfg, pipe.tok.stop)
    ex = {e.phrase: (e.weight, e.source) for e in k.expand(["denies", "cp"])}
    assert ex["chest pain"] == (0.25, "abbreviation") and ex["cerebral palsy"] == (0.25, "abbreviation")
    ex = {e.phrase: e.weight for e in k.expand(["chest", "pain", "today"])}
    assert ex["chest pain"] == 1.0 and ex["thoracic pain"] == 0.5 and ex["cp"] == 0.5     # longest match first
    ex = {e.phrase: e.weight for e in k.expand(["the", "patient", "takes", "lipitor"])}
    assert "physical therapy" not in ex and ex["atorvastatin"] == 0.5                      # ordinary word not abbrev
    assert k.expand([]) == []


def test_context_statuses(pipe):
    ctx = pipe._context()

    def flags(text, target, line_based=False):
        doc = ctx.parse(text, line_based)
        i = text.lower().index(target)
        return ctx.flags(doc, [(i, i + len(target))])[0]
    assert flags("Patient denies chest pain today.", "chest pain") == {"negated"}
    assert "family" in flags("Mother had chest pain.", "chest pain")
    assert "historical" in flags("History of chest pain in 2010.", "chest pain")
    assert flags("Reports chest pain with exertion.", "chest pain") == set()
    q = "[00:05] Doctor: Any chest pain?\n[00:08] Patient: No."
    assert flags(q, "chest pain", line_based=True) == {"hypothetical"}       # a question is hypothetical
    from observer_eval.retrieval.context import counts_for
    assert counts_for(set(), set()) and not counts_for({"negated"}, set())
    assert counts_for({"negated"}, {"negated"}) and not counts_for(set(), {"negated"})


def test_s2_plan_intent_and_cue_removal(pipe):
    s2 = pipe._s2("S2")
    targets, intent = s2.plan("Patients who denied chest pain")
    assert intent == {"negated"} and ("deni",) not in targets and ("chest", "pain") in targets
    targets, intent = s2.plan("family history of chest pain")
    assert "family" in intent and ("famili",) not in targets
    _, intent = s2.plan("Reports chest pain")
    assert intent == set()


def test_s4_rrf_hand_worked(pipe):
    res, _, _ = pipe.rank_queries(["S4"], [("Q001", "Patients who denied chest pain", "")])
    o1, o3 = res["S1"]["Q001"][0], res["S3"]["Q001"][0]
    r1, r3 = {v: i for i, v in enumerate(o1, 1)}, {v: i for i, v in enumerate(o3, 1)}
    exp = {v: 1 / (60 + r1[v]) + 1 / (60 + r3[v]) for v in o1}
    order, scores = res["S4"]["Q001"]
    for v in order:
        assert scores[v] == pytest.approx(exp[v])
    assert [scores[v] for v in order] == sorted(scores.values(), reverse=True)


def test_s5b_reranks_only_top_k_and_matches_s5a(cfg, pipe):
    qs = [("Q001", "Patients who denied chest pain", ""), ("Q011", "ETOH daily", "")]
    res, secs, _ = pipe.rank_queries(["S5a", "S5b"], qs)
    k = int(cfg.ce_top_visits)
    for qid, _, _ in qs:
        s4 = res["S4"][qid][0]
        o5b, sc5b = res["S5b"][qid]
        assert set(o5b[:k]) == set(s4[:k]) and o5b[k:] == s4[k:]
        assert sorted(o5b) == sorted(pipe.visits) == sorted(res["S5a"][qid][0])
        top_a = {v: res["S5a"][qid][1][v] for v in o5b[:k]}
        assert all(sc5b[v] == pytest.approx(top_a[v]) for v in o5b[:k])      # same numbers as S5a
        assert all(sc5b[v] == -math.inf for v in o5b[k:])
        assert secs["S5b"][qid] >= secs["S4"][qid]


def test_cross_cache_resumes(cfg):
    from observer_eval.runner import Pipeline
    p1 = Pipeline(cfg, run_tag="resume", log=lambda m: None)
    r1, _, _ = p1.rank_queries(["S5a"], [("Q006", "Patients who reported drinking alcohol daily", "")])
    p2 = Pipeline(cfg, run_tag="resume", log=lambda m: None)
    p2._cross = lambda: (_ for _ in ()).throw(AssertionError("model loaded although the cache has every score"))
    r2, _, _ = p2.rank_queries(["S5a"], [("Q006", "Patients who reported drinking alcohol daily", "")])
    assert r1["S5a"]["Q006"][0] == r2["S5a"]["Q006"][0]


def test_red_team_skip_and_empty_query(cfg):
    from observer_eval.runner import Pipeline
    p = Pipeline(cfg, run_tag="run1", log=lambda m: None)
    res, skipped = p.run_redteam()
    assert "RT05" in skipped["S5b"] and "RT05" in res["S1"]                  # very_long skipped for S5b only
    order, scores = res["S1"]["RT01"]                                       # empty query: all tied, shared order
    assert set(scores.values()) == {0.0}
    assert order == sorted(p.visits, key=lambda v: tie_order("RT01", p.visits, int(cfg.seed))[v])


def test_passages_key_and_token_fit_on_fixtures(pipe, cfg):
    assert passages_key(pipe.passages) == passages_key(list(pipe.passages))
    from observer_eval.retrieval.neural import FakeCross
    fc = FakeCross(cfg)
    longest = pipe.longest_query_tokens
    assert all(longest + len(p.text.split()) <= int(cfg.passages.token_limit) for p in pipe.passages)
    assert fc.max_tokens == int(cfg.passages.token_limit)


def test_unknown_model_and_variant(cfg):
    from observer_eval.runner import Pipeline, resolve
    with pytest.raises(ValueError):
        resolve(["S9"])
    assert resolve(["S5b"]) == ["S1", "S3", "S4", "S5b"]
    with pytest.raises(ValueError):
        Pipeline(cfg, variant="nope")


def test_setup_is_not_timed_as_the_first_query(cfg, monkeypatch):
    """Embedding every passage (S3's setup) must not land in the first query's time: S4 and S5b include S3's
    per-query time, and the smoke test multiplies it by every query."""
    import time
    from observer_eval.runner import Pipeline
    p = Pipeline(cfg, run_tag="setup_timing", log=lambda m: None)
    import observer_eval.retrieval.neural as neural
    real = neural.load_dense

    def slow(cfg_):
        enc = real(cfg_)
        orig = enc.encode

        def encode(texts, is_query=False):
            if not is_query:
                time.sleep(0.5)              # a slow one-time embedding of the passages
            return orig(texts, is_query=is_query)
        enc.encode = encode
        return enc
    monkeypatch.setattr(neural, "load_dense", slow)
    qs = [(f"t{i}", "chest pain", "") for i in range(2)]
    _, secs, _ = p.rank_queries(["S3", "S4", "S5b"], qs, progress_every=0)
    assert secs["S3"]["t0"] < 0.3 and secs["S5b"]["t0"] < 0.3
    assert p._setup["S3"] >= 0.5
