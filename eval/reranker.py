"""Supervised re-ranker (protocol 3.3; docs/OUTPUTS.md section 9): appendix only, descriptive, no p-values.

- Inputs per (query, visit): the S1-S5 visit scores (from the run files) and the ConText counts of the query's terms
  in the visit (affirmed, negated, historical, family, hypothetical; results/runs/context_counts.json).
- Model: L2-regularized logistic regression on standardized inputs. Its one setting, C, is chosen from
  config.RERANKER_C_GRID by inner cross-validation on the training topics only (mean AP of the inner held-out topics).
- Nested topic-grouped cross-validation over all scored topics: 5 outer folds stratified by question type (seed
  5980), all 5 wordings of a topic in the same fold. Every topic is scored by a model that never saw it.
- Training rows are the condensed visits (unsure visits left out); every visit is ranked at test time, ties by the
  shared random order, and scored on the condensed list like every other model.
"""
import json
from pathlib import Path

import numpy as np

from eval.metrics import condense, score_query
from eval.scoring import write_rows
from eval.stats import interval, resamples
from pipeline import config
from pipeline.ranking import rank

FEATURES = (*config.MAIN_MODELS, "affirmed", "negated", "historical", "family", "hypothetical")


def load_context_counts(path=None):
    path = Path(path or config.RUNS_DIR / "context_counts.json")
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {q: {int(v): c for v, c in d.items()} for q, d in raw.items()}


def feature_rows(runs, counts, queries, visits):
    """{qid: (visits, X)} with one row per visit: the five model scores, then the five ConText counts."""
    out = {}
    for q in queries:
        qid = q.query_id
        if any(qid not in runs[m][1] for m in config.MAIN_MODELS) or qid not in counts:
            continue
        X = np.array([[runs[m][1][qid][v] for m in config.MAIN_MODELS] + list(counts[qid].get(v, [0] * 5))
                      for v in visits], dtype=float)
        out[qid] = (visits, X)
    return out


def _fit(X, y, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    return model.fit(X, y)


def _training_data(qids, feats, labels):
    Xs, ys = [], []
    for qid in qids:
        visits, X = feats[qid]
        keep = [i for i, v in enumerate(visits) if labels[qid][v] != -1]
        Xs.append(X[keep])
        ys.append(np.array([labels[qid][visits[i]] == 1 for i in keep], dtype=int))
    return np.vstack(Xs), np.concatenate(ys)


def _scores(model, qids, feats, labels, ties):
    """{qid: metrics} for the queries in qids, ranked by predicted probability."""
    out = {}
    for qid in qids:
        visits, X = feats[qid]
        p = model.predict_proba(X)[:, 1]
        order = rank(dict(zip(visits, p)), ties[qid])
        out[qid] = score_query(*condense(order, labels[qid]))
    return out


def _folds(topics, strata, n_folds, seed):
    from sklearn.model_selection import StratifiedKFold
    k = min(n_folds, min(np.unique(strata, return_counts=True)[1]))
    if k < 2:
        from sklearn.model_selection import KFold
        return list(KFold(n_folds, shuffle=True, random_state=seed).split(topics))
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(topics, strata))


def nested_cv(runs, counts, queries, labels, ties, exclude=(), n_folds=config.RERANKER_FOLDS,
              grid=config.RERANKER_C_GRID, seed=config.SEED):
    """Per-topic rows: topic_id, fold, C_chosen and every metric (mean of the topic's wordings)."""
    visits = sorted(next(iter(labels.values())))
    feats = feature_rows(runs, counts, queries, visits)
    by_topic, qtype = {}, {}
    for q in queries:
        if q.topic_id in exclude or q.query_id not in feats:
            continue
        by_topic.setdefault(q.topic_id, []).append(q.query_id)
        qtype[q.topic_id] = q.category
    topics = np.array(sorted(by_topic))
    strata = np.array([qtype[t] for t in topics])
    rows = []
    for fold, (train_i, test_i) in enumerate(_folds(topics, strata, n_folds, seed), 1):
        train_topics = topics[train_i]
        inner = _folds(train_topics, strata[train_i], n_folds - 1, seed)
        best_c, best_ap = None, -1.0
        for C in grid:
            aps = []
            for tr, va in inner:
                X, y = _training_data([q for t in train_topics[tr] for q in by_topic[t]], feats, labels)
                model = _fit(X, y, C)
                res = _scores(model, [q for t in train_topics[va] for q in by_topic[t]], feats, labels, ties)
                aps += [r["AP"] for r in res.values()]
            if np.mean(aps) > best_ap:
                best_c, best_ap = C, float(np.mean(aps))
        X, y = _training_data([q for t in train_topics for q in by_topic[t]], feats, labels)
        model = _fit(X, y, best_c)
        for t in topics[test_i]:
            res = _scores(model, by_topic[t], feats, labels, ties)
            row = {"topic_id": t, "fold": fold, "C_chosen": best_c}
            row.update({m: float(np.mean([r[m] for r in res.values()])) for m in config.METRICS})
            rows.append(row)
    return sorted(rows, key=lambda r: r["topic_id"])


def write_reranker(rows, out_dir=None):
    """appendix/reranker_cv.csv: the per-topic rows, then a summary row (topic_id "mean") with every metric's mean
    and the AP bootstrap interval."""
    if not rows:
        return None
    ap = np.array([r["AP"] for r in rows])
    mean, lo, hi = interval(ap, resamples(len(ap)))
    summary = {"topic_id": "mean", "fold": "", "C_chosen": "", "AP_ci_low": lo, "AP_ci_high": hi}
    summary.update({m: float(np.mean([r[m] for r in rows])) for m in config.METRICS})
    out = Path(out_dir or config.REPORTS_DIR / "appendix")
    return write_rows(out / "reranker_cv.csv", rows + [summary],
                      ["topic_id", "fold", "C_chosen", *config.METRICS, "AP_ci_low", "AP_ci_high"])
