"""Okapi BM25 written in the project (S1), with per-term query weights and filtered term frequencies (S2).
With every weight 1.0 and nothing filtered, S2's weighted score is exactly S1's."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np


class BM25Index:
    def __init__(self, passage_tokens: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.N = len(passage_tokens)
        self.lengths = np.array([len(t) for t in passage_tokens], dtype=float)
        self.avgdl = float(self.lengths.mean()) if self.N and self.lengths.sum() > 0 else 1.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, toks in enumerate(passage_tokens):
            for term, tf in Counter(toks).items():
                self.postings[term].append((i, tf))
        self.norm = self.k1 * (1 - self.b + self.b * self.lengths / self.avgdl)

    def df(self, term: str) -> int:
        return len(self.postings.get(term, ()))

    def idf_from_df(self, df: int) -> float:
        """Robertson-Sparck Jones IDF with +1 inside the log, so it is never negative."""
        return math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))

    def term_scores(self, tf_by_passage: dict[int, float], df: int) -> dict[int, float]:
        idf = self.idf_from_df(df)
        k1 = self.k1
        return {i: idf * tf * (k1 + 1) / (tf + self.norm[i]) for i, tf in tf_by_passage.items() if tf > 0}

    def score(self, query_weights: dict[str, float]) -> np.ndarray:
        """S1: sum over query terms of weight x IDF x BM25 term-frequency part."""
        out = np.zeros(self.N)
        for term, w in query_weights.items():
            post = self.postings.get(term)
            if not post:
                continue
            for i, s in self.term_scores(dict(post), len(post)).items():
                out[i] += w * s
        return out
