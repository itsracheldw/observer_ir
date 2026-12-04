"""S1: Okapi BM25 over passages (Robertson & Zaragoza, 2009), with MaxP (protocol 3.2).

Text processing: lowercase, words as runs of letters and digits, the NLTK English stopword list, the Porter stemmer
(original algorithm). k1 = 1.2, b = 0.75.

IDF is ln(1 + (N - n + 0.5) / (n + 0.5)), the form Lucene uses: it never goes negative, so a word found in more
than half the passages still counts a little instead of lowering the score.

Queries are weighted bags of terms ({term: weight}); S1 gives every query word weight 1 (a repeated word counts
twice), and S2 adds expansion terms at lower weights. S2 also scores over "counted mentions" only: it passes its own
postings (term -> passages and counts) while the passage lengths and IDF stay those of the whole corpus.
"""
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from pipeline import config

WORD = re.compile(r"[A-Za-z0-9]+")


@lru_cache(maxsize=1)
def stopwords():
    """The NLTK English stopword list, fetched once into data/vocab/nltk_data if it is not there yet."""
    import nltk
    path = str(config.ROOT / "data" / "vocab" / "nltk_data")
    if path not in nltk.data.path:
        nltk.data.path.insert(0, path)
    try:
        from nltk.corpus import stopwords as sw
        return frozenset(sw.words("english"))
    except LookupError:
        nltk.download("stopwords", download_dir=path, quiet=True)
        from nltk.corpus import stopwords as sw
        return frozenset(sw.words("english"))


@lru_cache(maxsize=1)
def _stemmer():
    from nltk.stem import PorterStemmer
    return PorterStemmer(mode=PorterStemmer.ORIGINAL_ALGORITHM)


@lru_cache(maxsize=200_000)
def stem(word):
    return _stemmer().stem(word)


def analyze_with_offsets(text):
    """[(term, start, end)]: stemmed, stopword-free terms of the text, with each word's character span."""
    stop = stopwords()
    out = []
    for m in WORD.finditer(text):
        w = m.group().lower()
        if w not in stop:
            out.append((stem(w), m.start(), m.end()))
    return out


def analyze(text):
    return [t for t, _, _ in analyze_with_offsets(text)]


def query_weights(text):
    """S1's query: every analyzed word at weight 1, repeats added."""
    return dict(Counter(analyze(text)))


class BM25:
    """A BM25 index over a list of texts (the passages)."""

    def __init__(self, texts, k1=config.BM25_K1, b=config.BM25_B, analyzed=None):
        self.k1, self.b = k1, b
        docs = analyzed if analyzed is not None else [analyze(t) for t in texts]
        self.n = len(docs)
        self.doc_len = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if self.n else 0.0
        # length normalization per passage: k1 * (1 - b + b * dl / avgdl)
        self.norm = k1 * (1 - b + b * self.doc_len / (self.avgdl or 1.0))
        tf = defaultdict(lambda: ([], []))
        for i, d in enumerate(docs):
            for term, c in Counter(d).items():
                tf[term][0].append(i)
                tf[term][1].append(c)
        self.postings = {t: (np.array(ix), np.array(c, dtype=float)) for t, (ix, c) in tf.items()}
        self.df = {t: len(ix) for t, (ix, _) in self.postings.items()}

    def idf(self, term):
        n = self.df.get(term, 0)
        return float(np.log(1.0 + (self.n - n + 0.5) / (n + 0.5)))

    def score(self, weights, postings=None):
        """Scores of every passage for a weighted query. `postings` replaces the index's own term counts (S2's
        counted mentions); IDF and lengths are always the whole corpus's."""
        postings = self.postings if postings is None else postings
        out = np.zeros(self.n)
        for term, w in weights.items():
            if term not in postings or w == 0:
                continue
            ix, tf = postings[term]
            out[ix] += w * self.idf(term) * tf * (self.k1 + 1) / (tf + self.norm[ix])
        return out
