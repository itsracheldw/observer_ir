"""Retrieval tests: embedding models, cross-encoder and dynamic cutoff code paths, with a fake sentence_transformers.

The fake model embeds text as a hashed bag of words, so these tests check the plumbing (prefixes, fusion, reranking,
cutoff), not model quality. Real models are compared by eval/harness.py and eval/ablation.py.
"""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import retrieval as rt  # noqa: E402
from core.data import load_visits  # noqa: E402

pytestmark = pytest.mark.skipif(not (ROOT / "data" / "Tables" / "note.csv").exists(), reason="needs data/Tables")
SEEN = {"encode": [], "pairs": []}


class FakeST:
    def __init__(self, name):
        self.name = name

    def encode(self, texts, normalize_embeddings=True, batch_size=32):
        SEEN["encode"].append(texts[0][:60])
        out = np.zeros((len(texts), 256))
        for i, t in enumerate(texts):
            for w in rt.tokenize(t):
                out[i, hash(w) % 256] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class FakeCE:
    def __init__(self, name):
        self.name = name

    def predict(self, pairs):
        SEEN["pairs"].extend(pairs)
        return np.array([len(set(rt.tokenize(q)) & set(rt.tokenize(p))) - 1.0 for q, p in pairs])


@pytest.fixture(autouse=True)
def fake_models(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeST, CrossEncoder=FakeCE))
    rt._LOADED.clear()
    yield
    rt._LOADED.clear()


@pytest.fixture(scope="module")
def corpus():
    return load_visits()


@pytest.mark.parametrize("system", ["minilm", "bge", "e5", "qwen3", "hybrid_qwen3", "observer_qwen3", "observer", "observer_bge", "observer_ce", "agent_sparse"])
def test_systems_build_and_search(corpus, system):
    s = rt.Searcher(corpus, rt.SYSTEMS[system])
    res = s.search("patients on insulin", k=10)
    assert 0 < len(res) <= 10 and len({r["doc_id"] for r in res}) == len(res)


def test_query_prefixes(corpus):
    SEEN["encode"].clear()
    rt.Searcher(corpus, rt.SYSTEMS["bge"]).search("insulin")
    assert any(t.startswith("Represent this sentence") for t in SEEN["encode"])
    SEEN["encode"].clear()
    rt.Searcher(corpus, rt.SYSTEMS["e5"]).search("insulin")
    assert any(t.startswith("passage: ") for t in SEEN["encode"]) and any(t.startswith("query: ") for t in SEEN["encode"])


def test_cross_encoder_reorders_head(corpus):
    SEEN["pairs"].clear()
    s = rt.Searcher(corpus, rt.SYSTEMS["observer_ce"])
    res = s.search("insulin", k=10)
    assert SEEN["pairs"] and all(0 <= r["score"] <= 1.5 for r in res)


def test_min_rel_cuts_tail(corpus):
    full = rt.Searcher(corpus, rt.SYSTEMS["observer_sparse"]).search("hypertension", k=20)
    cut = rt.Searcher(corpus, {**rt.SYSTEMS["observer_sparse"], "min_rel": 0.6}).search("hypertension", k=20)
    assert 1 <= len(cut) <= len(full)
    assert all(r["score"] >= 0.6 * cut[0]["score"] for r in cut)
    assert [r["doc_id"] for r in cut] == [r["doc_id"] for r in full[:len(cut)]]


def test_qwen3_query_instruction(corpus):
    SEEN["encode"].clear()
    rt.Searcher(corpus, rt.SYSTEMS["qwen3"]).search("insulin")
    assert any(t.startswith("Instruct: Given a researcher") for t in SEEN["encode"])


@pytest.mark.parametrize("agg", rt.AGGREGATIONS)
def test_chunk_aggregations(corpus, agg):
    res = rt.Searcher(corpus, {**rt.SYSTEMS["bm25"], "agg": agg}).search("insulin", k=10)
    assert len(res) == 10 and [r["score"] for r in res] == sorted((r["score"] for r in res), reverse=True)


def test_aggregation_math():
    chunks = [{"doc_id": "A"}, {"doc_id": "A"}, {"doc_id": "A"}, {"doc_id": "A"}, {"doc_id": "B"}]
    scores = [4.0, 0.0, 0.0, 0.0, 3.0]
    assert [d for d, *_ in rt.rank_visits(scores, chunks, 2, "max")] == ["A", "B"]
    assert [d for d, *_ in rt.rank_visits(scores, chunks, 2, "mean")] == ["B", "A"]   # A averages 1.0
    top = dict((d, s) for d, s, _ in rt.rank_visits(scores, chunks, 2, "top75"))
    assert top["A"] == 4.0 and top["B"] == 3.0


def test_multi_query_fusion(corpus):
    s = rt.Searcher(corpus, rt.SYSTEMS["agent_sparse"])
    fused = rt.multi_query_search(s, ["blood thinners", "apixaban", "Eliquis", "warfarin"], k=10)
    assert fused and len({r["doc_id"] for r in fused}) == len(fused)
