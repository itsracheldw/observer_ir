"""Retrieval: baselines, hybrid fusion, and the Milestone 3 system, all driven by one config.

A config is a dict:
    methods      which rankers to run: any of "bm25", "tfidf", "minilm" (two or more are fused with RRF)
    chunk_words  words per chunk for the keyword rankers (overlap is 1/8 of this)
    dense_chunk_words  words per chunk for MiniLM, which only reads ~256 tokens (about 190 words) of each input
    expand       add clinical synonyms/abbreviations to the query (core.clinical.expand_query)
    rerank       re-score the top `pool` visits by how the concept is mentioned (affirmed/negated/family/historical)
    pool         how many fused visits the reranker looks at

SYSTEMS holds the named configurations used by the harness, the ablations and the service.
"""
import re

import numpy as np

from core import clinical

TOP_K = 20
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
RRF_K = 60

BASE = {"methods": ["bm25"], "chunk_words": 512, "dense_chunk_words": 512, "expand": False, "rerank": False, "pool": 50}
SYSTEMS = {
    # Milestone 2 baselines
    "bm25": {**BASE, "methods": ["bm25"]},
    "tfidf": {**BASE, "methods": ["tfidf"]},
    "minilm": {**BASE, "methods": ["minilm"]},
    # Milestone 3: hybrid retrieval, then the full system
    "hybrid": {**BASE, "methods": ["bm25", "minilm"], "dense_chunk_words": 180},
    "observer": {**BASE, "methods": ["bm25", "minilm"], "dense_chunk_words": 180, "expand": True, "rerank": True},
    # the same pipeline without the dense model, for machines that can't download MiniLM
    "observer_sparse": {**BASE, "methods": ["bm25", "tfidf"], "expand": True, "rerank": True},
}


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def make_chunks(corpus, chunk_words):
    """Overlapping word windows per visit; diagnosis, codes, medications and date go at the top of every chunk."""
    overlap = chunk_words // 8
    chunks = []
    for doc in corpus:
        header = (f"diagnosis: {doc.get('diagnosis', '')} | icd: {doc.get('icd_code', '')} | "
                  f"medications: {doc.get('medications', '')} | date: {doc.get('visit_date', '')}")
        words = doc["text"].split()
        for start in range(0, max(len(words) - overlap, 1), chunk_words - overlap):
            chunks.append({"doc_id": doc["doc_id"], "text": header + "\n" + " ".join(words[start:start + chunk_words])})
    return chunks


def rank_visits(scores, chunks, k):
    """Chunk scores -> visits ranked by their best chunk. Returns [(doc_id, score, best chunk index)]."""
    ranked, seen = [], set()
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        doc_id = chunks[i]["doc_id"]
        if doc_id not in seen:
            seen.add(doc_id)
            ranked.append((doc_id, float(scores[i]), int(i)))
        if len(ranked) == k:
            break
    return ranked


class _BM25:
    def __init__(self, chunks):
        from rank_bm25 import BM25Okapi
        self.index = BM25Okapi([tokenize(c["text"]) for c in chunks], k1=1.5, b=0.75)

    def scores(self, query):
        return self.index.get_scores(tokenize(query))


class _TFIDF:
    def __init__(self, chunks):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))
        self.matrix = self.vec.fit_transform([c["text"] for c in chunks])

    def scores(self, query):
        return (self.matrix @ self.vec.transform([query]).T).toarray().ravel()


class _MiniLM:
    _model = None  # loaded once per process

    def __init__(self, chunks):
        from sentence_transformers import SentenceTransformer
        if _MiniLM._model is None:
            _MiniLM._model = SentenceTransformer(MINILM)
        self.emb = _MiniLM._model.encode([c["text"] for c in chunks], normalize_embeddings=True, batch_size=32)

    def scores(self, query):
        return self.emb @ _MiniLM._model.encode([query], normalize_embeddings=True)[0]


RANKERS = {"bm25": _BM25, "tfidf": _TFIDF, "minilm": _MiniLM}


class Searcher:
    def __init__(self, corpus, config):
        self.cfg = {**BASE, **config}
        self.visits = {d["doc_id"]: d for d in corpus}
        size = lambda m: self.cfg["dense_chunk_words"] if m == "minilm" else self.cfg["chunk_words"]
        sizes = {size(m) for m in self.cfg["methods"]}
        chunk_sets = {n: make_chunks(corpus, n) for n in sizes}
        self.chunks = {m: chunk_sets[size(m)] for m in self.cfg["methods"]}
        self.rankers = {m: RANKERS[m](self.chunks[m]) for m in self.cfg["methods"]}

    def search(self, query, k=TOP_K):
        """Return up to k results: {doc_id, score, chunk, context} best first."""
        q = clinical.expand_query(query) if self.cfg["expand"] else query
        depth = max(k, self.cfg["pool"])
        runs = {m: rank_visits(r.scores(q), self.chunks[m], depth) for m, r in self.rankers.items()}
        if len(runs) == 1:
            m = next(iter(runs))
            fused = {d: (s, self.chunks[m][i]["text"]) for d, s, i in runs[m]}
        else:  # reciprocal rank fusion; keep the best chunk from the first method that found the visit
            fused = {}
            for m, run in runs.items():
                for rank, (d, _, i) in enumerate(run, start=1):
                    s, text = fused.get(d, (0.0, self.chunks[m][i]["text"]))
                    fused[d] = (s + 1.0 / (RRF_K + rank), text)
        results = [{"doc_id": d, "score": s, "chunk": text, "context": None} for d, (s, text) in fused.items()]
        results.sort(key=lambda r: -r["score"])
        if self.cfg["rerank"]:
            intent = clinical.query_intent(query)
            head = results[: self.cfg["pool"]]
            for r in head:
                r["context"] = clinical.classify_mentions(self.visits[r["doc_id"]], query)
                r["score"] *= clinical.context_factor(r["context"], intent)
            results = sorted(head, key=lambda r: -r["score"]) + results[self.cfg["pool"]:]
        return results[:k]

    def __call__(self, query):
        """model_fn interface used by the harness: query -> ranked visit IDs."""
        return [r["doc_id"] for r in self.search(query)]
