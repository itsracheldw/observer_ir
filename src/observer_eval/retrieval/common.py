"""Shared by every model (masterplan 3.1): query cleanup, S1 tokenization, the shared tie order, MaxP, ranking
and TREC run files."""
from __future__ import annotations

import hashlib
import math
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np


def clean_query(text: str) -> str:
    """NFKC, drop format (Cf) and control (Cc) characters (ordinary whitespace becomes a space), lowercase,
    collapse spaces. Nothing else: any other rewriting belongs to S2."""
    t = unicodedata.normalize("NFKC", str(text or ""))
    t = "".join(" " if ch in "\t\n\r\x0b\x0c" else ch for ch in t
                if ch in "\t\n\r\x0b\x0c" or unicodedata.category(ch) not in ("Cf", "Cc"))
    return " ".join(t.split()).lower()


@lru_cache(maxsize=4)
def _stopwords(nltk_dir: str, vocab_dir: str = ""):
    """NLTK's English stopword list: from data/vocab/stopwords_english.txt (committed by `make vocab`, so a
    cluster without internet has it), else from NLTK's data folder, else downloaded."""
    f = Path(vocab_dir) / "stopwords_english.txt" if vocab_dir else None
    if f is not None and f.exists():
        return frozenset(w.strip() for w in f.read_text(encoding="utf-8").split() if w.strip())
    import nltk
    if nltk_dir:
        os.makedirs(nltk_dir, exist_ok=True)
        if nltk_dir not in nltk.data.path:
            nltk.data.path.insert(0, nltk_dir)
    try:
        from nltk.corpus import stopwords
        return frozenset(stopwords.words("english"))
    except LookupError:
        ok = nltk.download("stopwords", download_dir=nltk_dir or None, quiet=True)
        if not ok:
            raise RuntimeError("NLTK stopwords not available: run `make vocab` on a machine with internet")
        from nltk.corpus import stopwords
        return frozenset(stopwords.words("english"))


@lru_cache(maxsize=1)
def _stemmer():
    from nltk.stem import PorterStemmer
    return PorterStemmer()


@lru_cache(maxsize=200000)
def stem(word: str) -> str:
    return _stemmer().stem(word)


class Tokenizer:
    """S1's text processing: lowercase, words of letters/digits/underscores (underscored column names stay one
    token), NLTK English stopwords, Porter stemmer."""

    def __init__(self, cfg):
        self.pattern = re.compile(r"[a-z0-9]+" if cfg.bm25.split_underscores else r"[a-z0-9_]+")
        self.stop = _stopwords(str(cfg.paths.nltk_data), str(cfg.paths.vocab_dir))

    def with_offsets(self, text: str):
        """[(stemmed token, start, end)] in the original text (stopwords dropped)."""
        low = text.lower()
        return [(stem(m.group()), m.start(), m.end()) for m in self.pattern.finditer(low)
                if m.group() not in self.stop]

    def tokens(self, text: str) -> list[str]:
        return [t for t, _, _ in self.with_offsets(text)]

    def words(self, text: str) -> list[str]:
        """Lowercased words before stemming, stopwords kept (for vocabulary phrase matching)."""
        return self.pattern.findall(text.lower())


def tie_order(query_id: str, visits, seed: int) -> dict[int, int]:
    """{visit: position}: one random permutation of the visits per query, seeded from the seed and the query
    ID, shared by every model."""
    key = int(hashlib.sha256(f"{seed}:{query_id}".encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(key)
    vs = sorted(visits)
    perm = rng.permutation(len(vs))
    return {vs[i]: int(pos) for pos, i in enumerate(perm)}


def maxp(passages, scores, visits) -> dict[int, float]:
    """Visit score = its best passage's score; NaN passages are ignored; a visit with no scored passage gets
    -inf (it ranks last, ties by the shared order)."""
    best = {v: -math.inf for v in visits}
    for p, s in zip(passages, scores):
        s = float(s)
        if math.isnan(s):
            continue
        if p.visit in best and s > best[p.visit]:
            best[p.visit] = s
    return best


def best_passages(passages, scores, visits, idx=None) -> dict[int, int]:
    """{visit: index of its best-scoring passage} (the passage MaxP took the visit's score from); NaN ignored.
    idx limits the search to those passage indices."""
    best: dict[int, tuple[float, int]] = {}
    want = set(visits)
    for i in (range(len(passages)) if idx is None else idx):
        s = float(scores[i])
        v = passages[i].visit
        if math.isnan(s) or v not in want:
            continue
        if v not in best or s > best[v][0]:
            best[v] = (s, i)
    return {v: i for v, (_, i) in best.items()}


def rank(scores: dict, ties: dict, secondary: dict | None = None) -> list[int]:
    """Visits best first: higher score, then the secondary rank (lower first; S5a/S5b use S4's), then the
    shared random order."""
    def key(v):
        s = scores[v]
        s = -math.inf if s is None or (isinstance(s, float) and math.isnan(s)) else s
        return (-s, secondary.get(v, 10**9) if secondary else 0, ties[v])
    return sorted(scores, key=key)


def run_scores_for_file(order: list, scores: dict) -> list[tuple[int, float]]:
    """(visit, score) best first, with scores made strictly decreasing where ties or -inf would break the
    TREC convention, so the file's order is its ranking whatever tool reads it."""
    out, prev = [], math.inf
    finite = [scores[v] for v in order if math.isfinite(scores[v])]
    floor = (min(finite) if finite else 0.0) - 1.0
    for v in order:
        s = scores[v] if math.isfinite(scores[v]) else floor
        if s >= prev:
            s = math.nextafter(prev, -math.inf)
        out.append((v, s))
        prev = s
    return out


def write_trec(path: Path, run_name: str, rankings: dict) -> None:
    """rankings: {query_id: [(visit, score), ...] best first}."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for qid in rankings:
            for r, (v, s) in enumerate(rankings[qid], 1):
                fh.write(f"{qid} Q0 {v} {r} {s!r} {run_name}\n")
    os.replace(tmp, path)


def read_trec(path: Path) -> dict[str, list[tuple[int, float]]]:
    out: dict = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 6:
                continue
            qid, _, v, r, s = parts[:5]
            out.setdefault(qid, []).append((int(r), int(v), float(s)))
    return {q: [(v, s) for _, v, s in sorted(rows)] for q, rows in out.items()}
