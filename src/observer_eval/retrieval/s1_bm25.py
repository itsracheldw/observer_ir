"""S1: Okapi BM25 over the passages, k1 = 1.2, b = 0.75, MaxP (masterplan 3.2)."""
from __future__ import annotations

from collections import Counter

from observer_eval.retrieval.common import Tokenizer, clean_query
from observer_eval.retrieval.weighted_bm25 import BM25Index


class S1BM25:
    name = "S1"

    def __init__(self, passages, cfg, tokenizer: Tokenizer | None = None):
        self.tok = tokenizer or Tokenizer(cfg)
        self.passage_tokens = [self.tok.tokens(p.text) for p in passages]
        self.index = BM25Index(self.passage_tokens, cfg.bm25.k1, cfg.bm25.b)

    def query_weights(self, query: str) -> dict:
        return dict(Counter(self.tok.tokens(clean_query(query))))

    def score(self, query: str):
        return self.index.score(self.query_weights(query))
