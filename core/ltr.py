"""Learned ranker ("learning to rank"): a logistic regression that predicts whether a visit answers a question.

For each question, the candidates are the visits the keyword rankers find (top 50 from BM25 and TF-IDF on the expanded
query). Each (question, visit) pair gets the features below; the model turns them into a probability of relevance and
the visits are ranked by it. The weights are learned from the labels in data/golden_set.jsonl (eval/train_ranker.py)
and saved as plain JSON in models/ltr.json, so they can be read, compared and versioned.

Features (all computed per question, so scores are comparable across questions):
    bm25_rel, tfidf_rel        keyword score / best score for this question (0-1)
    bm25_rr, tfidf_rr          1 / rank in that ranker (0 if not in its top 50)
    bm25_plain_rel             BM25 on the question as typed, without synonym expansion
    rrf                        the fused score the hand-built pipeline uses, / best for this question
    bm25_mean_rel              BM25 averaged over all the visit's chunks (how much of the visit is about the topic)
    affirmed, negated, family, historical   log(1 + mentions of the concept in each context)
    no_mention                 1 if the visit never mentions the concept
    intent_match               1 if the visit has the context the question asks for (a denial for "denied ...",
                               a family mention for "family history of ...", a past mention for "history of ...",
                               an affirmed mention otherwise)
    in_diagnosis, in_medications   the concept appears in the visit's diagnosis list / medication orders
    log_words                  log of the visit's note length
Optional semantic features (train with `python eval/train_ranker.py --dense qwen3`; the saved model records them):
    dense_rel, dense_rr        Qwen3-Embedding similarity of the question and the visit's best chunk / best score, and
                               1 / its rank; the embedding model's top visits also join the candidates
"""
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from core import clinical

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "ltr.json"
DEPTH = 50
FEATURES = ["bm25_rel", "tfidf_rel", "bm25_rr", "tfidf_rr", "bm25_plain_rel", "rrf", "bm25_mean_rel", "affirmed", "negated", "family",
            "historical", "no_mention", "intent_match", "in_diagnosis", "in_medications", "log_words"]
DENSE_FEATURES = ["dense_rel", "dense_rr"]


def feature_names(dense=None):
    return FEATURES + (DENSE_FEATURES if dense else [])


def candidates(searcher, query, depth=DEPTH, dense=None):
    """Feature rows for every candidate visit of one question: [{doc_id, chunk, context, features: {...}}].
    dense: the key of an embedding ranker in searcher.rankers (e.g. "qwen3") to add semantic features and candidates."""
    from core.retrieval import RRF_K, rank_visits, tokenize
    query = clinical.normalize_query(query)
    if not tokenize(query):
        return []
    expanded = clinical.expand_query(query)
    runs, chunks = {}, {}
    for m in ("bm25", "tfidf"):
        sc = np.asarray(searcher.rankers[m].scores(expanded), dtype=float)
        runs[m] = [x for x in rank_visits(sc, searcher.chunks[m], depth) if x[1] > 0]
    bm25_scores = np.asarray(searcher.rankers["bm25"].scores(expanded), dtype=float)
    mean_s = {d: s for d, s, _ in rank_visits(bm25_scores, searcher.chunks["bm25"], len(searcher.visits), "mean")}
    best_mean = max(mean_s.values(), default=1.0) or 1.0
    plain = [x for x in rank_visits(np.asarray(searcher.rankers["bm25"].scores(query), dtype=float),
                                    searcher.chunks["bm25"], depth) if x[1] > 0]
    pos = {m: {d: (rank, s, i) for rank, (d, s, i) in enumerate(run, 1)} for m, run in runs.items()}
    dpos = {}
    if dense:
        dsc = np.asarray(searcher.rankers[dense].scores(query), dtype=float)  # embeddings read the question as typed
        drun = rank_visits(dsc, searcher.chunks[dense], depth)
        dbest = max((s for _, s, _ in drun), default=1.0) or 1.0
        dpos = {d: (rank, max(s, 0.0) / dbest, i) for rank, (d, s, i) in enumerate(drun, 1)}
    plain_s = {d: s for d, s, _ in plain}
    ids = list(dict.fromkeys([d for run in runs.values() for d, _, _ in run] + list(dpos)))
    if not ids:
        return []
    best = {m: max((s for _, s, _ in run), default=1.0) or 1.0 for m, run in runs.items()}
    best_plain = max(plain_s.values(), default=1.0) or 1.0
    rrf = {d: sum(1.0 / (RRF_K + pos[m][d][0]) for m in pos if d in pos[m]) or 0.0 for d in ids}
    best_rrf = max(rrf.values()) or 1.0
    groups, words = clinical.query_concepts(query)
    intent = clinical.query_intent(query)
    rows = []
    for d in ids:
        v = searcher.visits[d]
        ctx = clinical.classify_mentions(v, query)
        if "negated" in intent:
            match = ctx["negated"] > 0
        elif "family" in intent:
            match = ctx["family"] > 0
        elif "historical" in intent:
            match = ctx["historical"] > 0
        else:
            match = ctx["affirmed"] > 0
        m0 = next((m for m in ("bm25", "tfidf") if d in pos[m]), None)
        f = {"bm25_rel": pos["bm25"][d][1] / best["bm25"] if d in pos["bm25"] else 0.0,
             "tfidf_rel": pos["tfidf"][d][1] / best["tfidf"] if d in pos["tfidf"] else 0.0,
             "bm25_rr": 1.0 / pos["bm25"][d][0] if d in pos["bm25"] else 0.0,
             "tfidf_rr": 1.0 / pos["tfidf"][d][0] if d in pos["tfidf"] else 0.0,
             "bm25_plain_rel": plain_s.get(d, 0.0) / best_plain, "rrf": rrf[d] / best_rrf,
             "bm25_mean_rel": max(mean_s.get(d, 0.0), 0.0) / best_mean,
             "affirmed": math.log1p(ctx["affirmed"]), "negated": math.log1p(ctx["negated"]),
             "family": math.log1p(ctx["family"]), "historical": math.log1p(ctx["historical"]),
             "no_mention": float(not any(ctx.values())), "intent_match": float(match),
             "in_diagnosis": float(bool(clinical.find_mention(v["diagnosis"].lower(), groups, words))),
             "in_medications": float(bool(clinical.find_mention(v["medications"].lower(), groups, words))),
             "log_words": math.log1p(len(v["text"].split()))}
        if dense:
            f["dense_rel"] = dpos[d][1] if d in dpos else 0.0
            f["dense_rr"] = 1.0 / dpos[d][0] if d in dpos else 0.0
        chunk = searcher.chunks[m0][pos[m0][d][2]]["text"] if m0 else searcher.chunks[dense][dpos[d][2]]["text"]
        rows.append({"doc_id": d, "chunk": chunk, "context": ctx, "features": f})
    return rows


def matrix(rows, features=FEATURES):
    return np.array([[r["features"][k] for k in features] for r in rows], dtype=float)


class Ranker:
    """A trained model loaded from JSON: standardize features, then logistic regression."""

    def __init__(self, spec):
        self.spec = spec
        self.mean, self.scale = np.array(spec["mean"]), np.array(spec["scale"])
        self.coef, self.intercept = np.array(spec["coef"]), spec["intercept"]

    @classmethod
    def load(cls, path=MODEL_PATH):
        with open(path, encoding="utf-8") as f:
            spec = json.load(f)
        if spec["features"] not in (FEATURES, FEATURES + DENSE_FEATURES):
            raise ValueError(f"{path} was trained with different features; retrain with eval/train_ranker.py")
        return cls(spec)

    def predict(self, X):
        z = (X - self.mean) / self.scale @ self.coef + self.intercept if len(X) else np.array([])
        return 1 / (1 + np.exp(-z))

    def rank(self, rows):
        if not rows:
            return []
        p = self.predict(matrix(rows, self.spec["features"]))
        out = [{"doc_id": r["doc_id"], "score": float(s), "chunk": r["chunk"], "context": r["context"]}
               for r, s in zip(rows, p)]
        return sorted(out, key=lambda r: -r["score"])


def fit(rows_by_query, labels_by_query, C=1.0, dense=None):
    """Train on (question, visit) pairs. Returns the JSON-ready model spec."""
    from sklearn.linear_model import LogisticRegression
    features = feature_names(dense)
    X = np.vstack([matrix(rows_by_query[q], features) for q in rows_by_query if rows_by_query[q]])
    y = np.array([labels_by_query[q].get(r["doc_id"], 0) for q in rows_by_query for r in rows_by_query[q]])
    mean, scale = X.mean(axis=0), X.std(axis=0)
    scale[scale == 0] = 1.0
    model = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
    model.fit((X - mean) / scale, y)
    return {"features": features, "dense": dense, "mean": mean.tolist(), "scale": scale.tolist(), "coef": model.coef_[0].tolist(),
            "intercept": float(model.intercept_[0]), "C": C, "n_pairs": int(len(y)), "n_positive": int(y.sum()),
            "n_queries": len(rows_by_query), "trained": datetime.now().strftime("%Y-%m-%d %H:%M")}
