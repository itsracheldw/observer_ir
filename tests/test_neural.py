"""S3, S5, S5b plumbing and the token check (protocol 3.1-3.3), with made-up tokenizers, encoders and scorers.

No model or tokenizer is downloaded: the real ones are only loaded by the run command and the pre-run check.
"""
import numpy as np
import pytest

from pipeline import config
from pipeline.data import Corpus, Source
from pipeline.models import neural
from pipeline.passages import Passage
from pipeline.queries import Query


class WordTokenizer:
    """One token per word; a (query, passage) pair adds 3 special tokens, as BERT's [CLS] q [SEP] p [SEP] does."""

    def encode(self, text, add_special_tokens=False):
        return text.split()

    def __call__(self, text, text_pair=None, add_special_tokens=False):
        ids = text.split() + (text_pair.split() if text_pair else [])
        if add_special_tokens:
            ids = ids + ["[S]"] * (3 if text_pair is not None else 2)
        return {"input_ids": ids}


def queries(*texts):
    return [Query(f"Q{i}", "T1", "", "", "clinical", t) for i, t in enumerate(texts)]


def test_prompt_formats_follow_the_model_cards():
    assert neural.embed_query_text("chest pain") == f"Instruct: {config.TASK_TEXT}\nQuery:chest pain"
    body = neural.qwen_rerank_body("q words", "p words")
    assert body == f"<Instruct>: {config.TASK_TEXT}\n<Query>: q words\n<Document>: p words"
    tok = WordTokenizer()
    ids = neural.qwen_rerank_ids(tok, "q", "p")
    assert ids[:len(tok.encode(neural.QWEN_RERANK_PREFIX))] == tok.encode(neural.QWEN_RERANK_PREFIX)
    assert ids[-len(tok.encode(neural.QWEN_RERANK_SUFFIX)):] == tok.encode(neural.QWEN_RERANK_SUFFIX)
    assert neural.medcpt_ids(tok, "a b", "c") == ["a", "b", "c", "[S]", "[S]", "[S]"]


def test_token_limits_use_the_longest_query_and_the_full_input():
    tok = WordTokenizer()
    qs = queries("short", "a much longer query here")
    limits, info = neural.token_limits(qs, tok, tok, limit=40)
    (count_s5, b5), (count_s5b, b5b) = limits
    assert b5 == b5b == 40
    overhead_s5 = len(neural.qwen_rerank_ids(tok, "a much longer query here", ""))
    assert count_s5("one two three") == overhead_s5 + 3
    assert count_s5b("one two three") == 5 + 3 + 3          # longest query (5 words) + passage + 3 specials
    assert info["S5b_longest_query_input_tokens"] == 5 + 3
    only_s5, info2 = neural.token_limits(qs, tok, None, limit=40, with_medcpt=False)
    assert len(only_s5) == 1 and "S5b_longest_query_input_tokens" not in info2


def test_prerun_token_check_splits_and_records(monkeypatch):
    from test_prerun_checks import load_prerun
    pr = load_prerun()
    tok = WordTokenizer()
    budget_words = 4
    # S5's full input = its fixed prompt words + the query + the passage; set the limit so 4 passage words fit
    overhead = len(neural.qwen_rerank_ids(tok, "q", ""))
    monkeypatch.setattr(config, "PASSAGE_TOKEN_LIMIT", overhead + budget_words)
    corpus = Corpus(visits=[1], docs={1: [Source("note", "note 1", "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10")]},
                    fingerprint="x")
    out = {}
    passages = pr.token_check(corpus, out, queries=queries("q"), tokenizers=(tok, tok))
    assert out["token_check"]["pass"] and out["token_check"]["windows_split"] == 1
    assert out["passages_split_for_token_limit"] == 1
    assert all(len(p.text.split()) <= budget_words for p in passages)
    assert " ".join(p.text for p in passages).split() == [f"w{i}" for i in range(1, 11)]   # nothing lost



def test_prerun_token_check_not_run_counts_as_a_problem():
    from test_prerun_checks import load_prerun
    pr = load_prerun()
    corpus = Corpus(visits=[1], docs={1: [Source("note", "note 1", "w1 w2")]}, fingerprint="x")
    out = {}
    passages = pr.token_check(corpus, out, run=False)
    assert out["token_check"] is None and len(passages) == 1
    assert any("token check not run" in p for p in pr.problems)


class FakeEncoder:
    """Embeds a text as normalized counts of the letters a, b, c."""

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        rows = np.array([[t.count("a"), t.count("b"), t.count("c")] for t in texts], dtype=np.float32) + 1e-6
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def test_dense_retriever_scores_by_cosine_and_caches(tmp_path):
    ps = [Passage(1, "note", 0, "aaa"), Passage(2, "note", 0, "bbb"), Passage(2, "transcript", 1, "aab")]
    enc = FakeEncoder()
    s3 = neural.DenseRetriever(ps, encoder=enc, cache_dir=tmp_path, fingerprint="f" * 64)
    scores = s3.score("aaaa")                      # the instruction adds letters; "a" still dominates
    assert scores.argmax() == 0 and scores[1] < scores[2]
    assert len(list(tmp_path.glob("s3_*.npy"))) == 1
    enc2 = FakeEncoder()
    again = neural.DenseRetriever(ps, encoder=enc2, cache_dir=tmp_path, fingerprint="f" * 64)
    assert enc2.calls == 0 and np.allclose(again.matrix, s3.matrix)      # served from the cache
    other = neural.DenseRetriever(ps[:2], encoder=FakeEncoder(), cache_dir=tmp_path, fingerprint="f" * 64)
    assert other.matrix.shape[0] == 2                                     # other passages, other cache file


def test_cross_encoder_retriever_scores_every_passage():
    ps = [Passage(1, "note", 0, "x"), Passage(2, "note", 0, "yy")]
    seen = {}

    def scorer(query, texts):
        seen["query"], seen["texts"] = query, texts
        return [len(t) for t in texts]

    s5 = neural.CrossEncoderRetriever(ps, scorer=scorer)
    assert list(s5.score("q")) == [1.0, 2.0] and seen == {"query": "q", "texts": ["x", "yy"]}


def test_yes_probability_is_softmax_over_yes_and_no():
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0]])   # vocabulary of 3; "no" = 0, "yes" = 1
    p = neural.yes_probability(logits, yes_id=1, no_id=0)
    assert p[0] == pytest.approx(1 / (1 + np.exp(-2.0))) and p[1] == pytest.approx(0.5)
