import os

import pytest

from core.llm_rerank import RerankUnavailable, llm_rerank, parse_grades


def test_parse_grades():
    assert parse_grades('ok {"grades": [3, 0, "2", 9]}', 5) == [3.0, 0.0, 2.0, 3.0, 0.0]
    assert parse_grades("no json", 2) == [0.0, 0.0]


def test_blocked_without_model(monkeypatch):
    monkeypatch.delenv("OBSERVER_RERANK_LLM", raising=False)
    with pytest.raises(RerankUnavailable):
        llm_rerank("q", [{"doc_id": "V1", "score": 0.5, "chunk": "x"}])
