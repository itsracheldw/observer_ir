"""Supervised re-ranker (masterplan 3.3, appendix): L2-regularized logistic regression on z-scored S1-S4 and S5a
scores (within each query) and ConText mention counts. Nested topic-grouped cross-validation over all topics:
outer folds stratified by question type (seed 5980), all five wordings of a topic in the same fold; C chosen by
inner cross-validation on the training folds only; unsure pairs left out of training and condensed out of
scoring."""
from __future__ import annotations

import hashlib
import math

import numpy as np

from observer_eval.eval.condensed import condense
from observer_eval.eval.metrics import metrics_for
from observer_eval.retrieval.common import rank, tie_order

FEATURE_MODELS = ["S1", "S2", "S3", "S4", "S5a"]


def assign_folds(topics_by_type: dict, k: int, seed: int, tag="outer") -> dict:
    """{topic: fold}: each question type's topics shuffled and dealt round-robin, so types spread over folds."""
    folds, start = {}, 0
    for qtype in sorted(topics_by_type):
        ts = sorted(topics_by_type[qtype])
        rng = np.random.default_rng(int(hashlib.sha256(f"{seed}:{tag}:{qtype}".encode()).hexdigest()[:16], 16))
        rng.shuffle(ts)
        for i, t in enumerate(ts):
            folds[t] = (start + i) % k
        start += len(ts)
    return folds


def build_features(runs: dict, queries, context_counts: dict, visits):
    """{qid: (visits, X)}: z-scored model scores plus 5 ConText counts per visit."""
    out = {}
    for q in queries:
        cols = []
        for m in FEATURE_MODELS:
            sc = dict(runs[m].get(q.query_id, []))
            vals = np.array([sc.get(v, np.nan) for v in visits], dtype=float)
            finite = vals[np.isfinite(vals)]
            fill = (finite.min() - 1.0) if finite.size else 0.0
            vals = np.where(np.isfinite(vals), vals, fill)
            sd = vals.std()
            cols.append((vals - vals.mean()) / sd if sd > 0 else np.zeros_like(vals))
        cc = context_counts.get(q.query_id, {})
        counts = np.array([cc.get(str(v), cc.get(v, [0, 0, 0, 0, 0])) for v in visits], dtype=float)
        out[q.query_id] = (list(visits), np.column_stack(cols + [np.log1p(counts)]))
    return out


def _fit(X, y, C, seed):
    from sklearn.linear_model import LogisticRegression
    if len(set(y)) < 2:
        return None
    model = LogisticRegression(C=C, max_iter=2000, random_state=seed)  # L2 is the default
    model.fit(X, y)
    return model


def _pairs(feats, labels, qids):
    X, y = [], []
    for q in qids:
        vs, F = feats[q]
        lab = labels.get(q, {})
        for i, v in enumerate(vs):
            if lab.get(v, -1) in (0, 1):
                X.append(F[i])
                y.append(lab[v])
    return (np.array(X), np.array(y)) if X else (np.zeros((0, 1)), np.zeros(0))


def _mean_ap(model, feats, labels, qids, seed):
    aps = []
    for q in qids:
        vs, F = feats[q]
        p = model.predict_proba(F)[:, 1]
        order = rank(dict(zip(vs, p)), tie_order(q, vs, seed))
        cv, rel, R = condense(order, labels.get(q, {}))
        if R:
            aps.append(metrics_for([rel[v] for v in cv], R)["AP"])
    return float(np.mean(aps)) if aps else float("nan")


def nested_cv(runs, queries, labels, context_counts, visits, cfg, excluded_topics=()):
    """Per-query rankings of the held-out topics, and the fold/C chosen per topic."""
    seed = int(cfg.seed)
    qs = [q for q in queries if q.topic_id not in excluded_topics]
    by_type = {}
    for q in qs:
        by_type.setdefault(q.qtype, set()).add(q.topic_id)
    k = int(cfg.reranker.folds)
    folds = assign_folds(by_type, k, seed)
    feats = build_features(runs, qs, context_counts, visits)
    rankings, chosen = {}, {}
    for f in range(k):
        test_q = [q.query_id for q in qs if folds[q.topic_id] == f]
        train = [q for q in qs if folds[q.topic_id] != f]
        if not test_q or not train:
            continue
        tb = {}
        for q in train:
            tb.setdefault(q.qtype, set()).add(q.topic_id)
        inner = assign_folds(tb, int(cfg.reranker.inner_folds), seed, tag=f"inner{f}")
        best_C, best = None, -math.inf
        for C in cfg.reranker.C_grid:
            scores = []
            for g in range(int(cfg.reranker.inner_folds)):
                tr = [q.query_id for q in train if inner[q.topic_id] != g]
                va = [q.query_id for q in train if inner[q.topic_id] == g]
                if not tr or not va:
                    continue
                X, y = _pairs(feats, labels, tr)
                m = _fit(X, y, float(C), seed)
                if m is not None:
                    scores.append(_mean_ap(m, feats, labels, va, seed))
            s = np.nanmean(scores) if scores else -math.inf
            if s > best:
                best, best_C = s, float(C)
        if best_C is None:
            best_C = 1.0
        X, y = _pairs(feats, labels, [q.query_id for q in train])
        model = _fit(X, y, best_C, seed)
        if model is None:
            continue
        for qid in test_q:
            vs, F = feats[qid]
            p = model.predict_proba(F)[:, 1]
            order = rank(dict(zip(vs, p)), tie_order(qid, vs, seed))
            rankings[qid] = [(v, float(dict(zip(vs, p))[v])) for v in order]
        for q in qs:
            if folds[q.topic_id] == f:
                chosen[q.topic_id] = {"fold": f, "C": best_C}
    return rankings, chosen
