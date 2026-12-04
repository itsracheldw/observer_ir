"""S2: BM25 + clinical knowledge (masterplan 3.2), and its appendix halves S2a (expansion only) and S2b (ConText
only). S1 in every other respect: same tokens, IDF from the unfiltered passages, full passage length."""
from __future__ import annotations

from collections import Counter

import numpy as np

from observer_eval.retrieval.common import Tokenizer, clean_query
from observer_eval.retrieval.context import FLAGS, counts_for
from observer_eval.retrieval.weighted_bm25 import BM25Index


class S2Clinical:
    def __init__(self, passages, cfg, tokenizer: Tokenizer, knowledge=None, context=None, name="S2"):
        self.name = name
        self.passages = passages
        self.tok, self.knowledge, self.context = tokenizer, knowledge, context
        self.cfg = cfg
        self.offsets = [tokenizer.with_offsets(p.text) for p in passages]
        self.index = BM25Index([[t for t, _, _ in o] for o in self.offsets], cfg.bm25.k1, cfg.bm25.b)
        self._docs: dict[int, object] = {}
        self._phrase_df: dict[tuple, int] = {}
        self.last_counts = None
        if context is not None:
            for i in range(len(passages)):
                self._doc(i)

    def _doc(self, i):
        d = self._docs.get(i)
        if d is None:
            p = self.passages[i]
            d = self.context.parse(p.text, line_based="\n" in p.text)
            self._docs[i] = d
        return d

    def plan(self, query: str):
        """(targets {token tuple: weight}, intent set)."""
        q = clean_query(query)
        offs = self.tok.with_offsets(q)
        intent, cues = set(), []
        if self.context is not None and offs:
            intent, cues = self.context.query_intent(q, [(a, b) for _, a, b in offs])

        def in_cue(a, b):
            return any(a < cb and b > ca for ca, cb in cues)
        weights = Counter(t for t, a, b in offs if not in_cue(a, b))
        targets = {(t,): float(w) * self.cfg.expansion.original_weight for t, w in weights.items()}
        if self.knowledge is not None:
            for e in self.knowledge.expand(self.tok.words(q)):
                tt = tuple(self.tok.tokens(e.phrase))
                if not tt or tt in targets and e.source != "phrase":
                    continue
                if e.source == "phrase":
                    targets.setdefault(tt, self.cfg.expansion.original_weight)
                elif tt not in targets or targets[tt] < e.weight:
                    targets[tt] = e.weight
        return targets, intent

    def _occurrences(self, i, tt):
        toks = self.offsets[i]
        n = len(tt)
        out = []
        for k in range(len(toks) - n + 1):
            if toks[k][0] == tt[0] and all(toks[k + j][0] == tt[j] for j in range(1, n)):
                out.append((toks[k][1], toks[k + n - 1][2]))
        return out

    def _df(self, tt, cand):
        if len(tt) == 1:
            return self.index.df(tt[0])
        if tt not in self._phrase_df:
            self._phrase_df[tt] = sum(1 for i in cand if self._occurrences(i, tt))
        return self._phrase_df[tt]

    def score(self, query: str) -> np.ndarray:
        targets, intent = self.plan(query)
        N = len(self.passages)
        out = np.zeros(N)
        counts = np.zeros((N, 5))
        occ_by_passage: dict[int, list] = {}
        for tt in targets:
            cand = [i for i, _ in self.index.postings.get(tt[0], [])]
            for i in cand:
                occ = self._occurrences(i, tt)
                if occ:
                    occ_by_passage.setdefault(i, []).append((tt, occ))
        tf: dict[tuple, dict[int, float]] = {tt: {} for tt in targets}
        for i, items in occ_by_passage.items():
            spans = [s for _, occ in items for s in occ]
            flags = self.context.flags(self._doc(i), spans) if self.context is not None else [set()] * len(spans)
            k = 0
            for tt, occ in items:
                fl = flags[k:k + len(occ)]
                k += len(occ)
                tf[tt][i] = float(sum(counts_for(f, intent) for f in fl)) if self.context is not None \
                    else float(len(occ))
                for f in fl:
                    if not f:
                        counts[i, 0] += 1
                    for j, name in enumerate(FLAGS, 1):
                        if name in f:
                            counts[i, j] += 1
        for tt, w in targets.items():
            cand = [i for i, _ in self.index.postings.get(tt[0], [])]
            df = self._df(tt, cand)
            for i, s in self.index.term_scores(tf[tt], df).items():
                out[i] += w * s
        self.last_counts = counts
        return out
