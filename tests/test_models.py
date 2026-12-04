"""S1 BM25 (hand-worked), query cleanup, S2's expansion and ConText (made-up words)."""
import json
import math

import pytest

from pipeline.models import bm25
from pipeline.queries import clean


def test_clean():
    assert clean("ＣＨＥＳＴ​  Pain\x07\n") == "chest pain"


def test_analyzer_stopwords_and_stemming():
    assert bm25.analyze("The patients were running") == ["patient", "run"]


def test_bm25_hand_worked():
    docs = [["a", "b"], ["a", "c", "c"], ["d"]]
    idx = bm25.BM25(None, k1=1.2, b=0.75, analyzed=docs)
    avgdl = 2.0
    idf_c = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    norm = 1.2 * (1 - 0.75 + 0.75 * 3 / avgdl)
    expected = idf_c * 2 * 2.2 / (2 + norm)
    s = idx.score({"c": 1.0})
    assert s[1] == pytest.approx(expected) and s[0] == 0 and s[2] == 0
    assert idx.score({"c": 0.5})[1] == pytest.approx(expected / 2)          # weights scale linearly
    # counted-mention postings change term counts, never IDF or lengths
    import numpy as np
    only_one = {"c": (np.array([1]), np.array([1.0]))}
    assert idx.score({"c": 1.0}, only_one)[1] == pytest.approx(idf_c * 1 * 2.2 / (1 + norm))


@pytest.fixture
def toy_vocab(tmp_path, monkeypatch):
    (tmp_path / "drug_classes.json").write_text(json.dumps({"Zork Blocker": ["zorkamine", "zorkadol"]}))
    (tmp_path / "brands.json").write_text(json.dumps({"zorkamine": ["Zorkex"]}))
    (tmp_path / "abbreviations.json").write_text(json.dumps({"QZ": ["quux zeta", "quux zone"], "AS": ["as sense"]}))
    (tmp_path / "meta.json").write_text("{}")
    monkeypatch.setenv("OBSERVER_VOCAB_DIR", str(tmp_path))
    from core import knowledge
    knowledge.reset()
    yield
    knowledge.reset()


def test_expansion_longest_match_and_weights(toy_vocab):
    from pipeline.models.clinical import Expander, weighted_query
    ex = Expander()
    found = dict(ex.expand("any zork blockers or zorkex as qz"))
    assert set(found["zork blockers"]) == {("zorkamine", 0.5), ("zorkadol", 0.5)}
    assert found["zorkex"] == [("zorkamine", 0.5)]
    assert set(found["qz"]) == {("quux zeta", 0.25), ("quux zone", 0.25)}
    assert "as" not in found                                                # stopword, not an abbreviation
    assert dict(ex.expand("quux zone")) == {"quux zone": [("QZ", 0.5)]}     # long form -> short form
    w = weighted_query("qz", ex.expand("qz"))
    assert w["qz"] == 1.0 and w["quux"] == 0.5 and w["zeta"] == 0.25


def test_context_negation_question_and_intent():
    pytest.importorskip("medspacy")
    from pipeline.models.clinical import ContextTagger, NEGATED, HYPOTHETICAL, FAMILY, counted_postings, query_intent
    t = ContextTagger()
    text = "[00:01] S1: any blorp today? [A/P]\n[00:02] S2: No blorp. Mother had glimp."
    tagged, _ = t.tag_lines(text, questions_hypothetical=True)
    def has(word, bit):
        return any(text[s:e] == word and f & bit for s, e, f in tagged)
    assert has("blorp", HYPOTHETICAL) and has("blorp", NEGATED) and has("glimp", FAMILY)
    assert not any(text[s:e] == "S2" for s, e, _ in tagged)      # the speaker prefix is not read
    intent, rest = query_intent("patient denied blorp", t)
    assert intent == NEGATED and "denied" not in rest and "blorp" in rest
    assert query_intent("blorp", t) == (0, "blorp")
    post = counted_postings([[("blorp", NEGATED), ("blorp", 0)], [("blorp", 0)]], NEGATED)
    assert list(post["blorp"][0]) == [0] and list(post["blorp"][1]) == [1.0]


def test_s2_counts_only_mentions_with_the_query_status(toy_vocab):
    pytest.importorskip("medspacy")
    from pipeline.models.clinical import ClinicalBM25, ContextTagger, Expander, passage_mentions
    from pipeline.passages import Passage
    ps = [Passage(1, "note", 0, "No blorp found."), Passage(2, "note", 0, "Blorp found today."),
          Passage(3, "note", 0, "Glimp only.")]
    tagger = ContextTagger()
    index = bm25.BM25([p.text for p in ps])
    mentions = passage_mentions(ps, tagger)
    s2 = ClinicalBM25(index, mentions, Expander(), tagger)
    affirmed = s2.score("blorp")
    assert affirmed[1] > 0 and affirmed[0] == 0 and affirmed[2] == 0     # the denial does not count
    denied = s2.score("denied blorp")
    assert denied[0] > 0 and denied[1] == 0                              # only the denial counts
    s2a = ClinicalBM25(index, None, Expander(), tagger, context=False)   # expansion only: both mentions count
    plain = s2a.score("blorp")
    assert plain[0] > 0 and plain[1] > 0
