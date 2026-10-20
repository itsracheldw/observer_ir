"""The three Milestone 2 baselines. Each build_* function indexes the corpus and returns a
model_fn(query) -> list of doc_ids, best first, so the harness can swap models freely.

  bm25    simple baseline (lexical)
  tfidf   simple baseline (lexical)
  minilm  off-the-shelf open-source reference (sentence-transformers/all-MiniLM-L6-v2)
"""
import re

import numpy as np

TOP_K = 20
CHUNK_WORDS, OVERLAP = 512, 64  # frozen chunk config from our evaluation plan
MINILM = "sentence-transformers/all-MiniLM-L6-v2"


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def make_chunks(corpus):
    """Split each visit into overlapping chunks. Structured fields go at the top of every chunk."""
    chunks = []
    for doc in corpus:
        header = (f"diagnosis: {doc.get('diagnosis', '')} | icd: {doc.get('icd_code', '')} | "
                  f"medications: {doc.get('medications', '')} | date: {doc.get('visit_date', '')}")
        words = doc["text"].split()
        for start in range(0, max(len(words) - OVERLAP, 1), CHUNK_WORDS - OVERLAP):
            chunks.append({"doc_id": doc["doc_id"], "text": header + "\n" + " ".join(words[start:start + CHUNK_WORDS])})
    return chunks


def rank_visits(scores, chunks, k=TOP_K):
    """Turn chunk scores into a ranked list of visits (a visit's score = its best chunk)."""
    ranked, seen = [], set()
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        doc_id = chunks[i]["doc_id"]
        if doc_id not in seen:
            seen.add(doc_id)
            ranked.append(doc_id)
        if len(ranked) == k:
            break
    return ranked


def build_bm25(corpus):
    from rank_bm25 import BM25Okapi
    chunks = make_chunks(corpus)
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks], k1=1.5, b=0.75)
    return lambda query: rank_visits(bm25.get_scores(tokenize(query)), chunks)


def build_tfidf(corpus):
    from sklearn.feature_extraction.text import TfidfVectorizer
    chunks = make_chunks(corpus)
    vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))
    doc_matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    return lambda query: rank_visits((doc_matrix @ vectorizer.transform([query]).T).toarray().ravel(), chunks)


def build_minilm(corpus):
    from sentence_transformers import SentenceTransformer
    chunks = make_chunks(corpus)
    model = SentenceTransformer(MINILM)
    doc_emb = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    return lambda query: rank_visits(doc_emb @ model.encode([query], normalize_embeddings=True)[0], chunks)


MODELS = {"bm25": build_bm25, "tfidf": build_tfidf, "minilm": build_minilm}
