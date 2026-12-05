"""Scoring and aggregation (masterplan 4.2): score each query on its condensed list; topic score = mean of its
five wordings; overall, question type and topic area = mean over topics; wording = mean over topics."""
from __future__ import annotations

import pandas as pd

from observer_eval.eval.condensed import condense
from observer_eval.eval.metrics import METRICS, metrics_for


def tie_in_top10(order, scores: dict, tol: float = 1e-12) -> bool:
    """Two adjacent visits among the first 11 with equal scores (a tie that can change the top 10)."""
    s = [scores.get(v) for v in order[:11]]
    return any(a is not None and b is not None and abs(a - b) <= tol for a, b in zip(s, s[1:]))


def score_runs(runs: dict, queries, labels: dict, excluded_topics=(), unsure_as=None, tol=1e-12):
    """runs: {model: {qid: [(visit, score), ...]}}. Returns (per-query DataFrame, condensed dict for the
    ir-measures check, {qid: condensed} for the random baseline)."""
    qmeta = {q.query_id: q for q in queries}
    rows, condensed, cq = [], {}, {}
    for model, run in runs.items():
        for qid, ranked in run.items():
            q = qmeta.get(qid)
            if q is None or q.topic_id in excluded_topics:
                continue
            order = [v for v, _ in ranked]
            scores = dict(ranked)
            visits, rel, R = condense(order, labels.get(qid, {}), unsure_as)
            if R == 0:
                continue
            m = metrics_for([rel[v] for v in visits], R)
            rows.append({"model": model, "query_id": qid, "topic_id": q.topic_id, "wording": q.wording,
                         "question_type": q.qtype, "topic_area": q.topic_area, **m,
                         "tie_in_top10": tie_in_top10(order, scores, tol)})
            condensed[(model, qid)] = (visits, rel)
            cq.setdefault(qid, (visits, rel, R))
    return pd.DataFrame(rows), condensed, cq


def per_topic(per_query: pd.DataFrame) -> pd.DataFrame:
    if per_query.empty:
        return per_query
    keep = ["model", "topic_id", "question_type", "topic_area"]
    return per_query.groupby(keep, as_index=False)[METRICS].mean()


def topic_matrix(per_topic_df: pd.DataFrame, models, metric: str, topics=None):
    """{model: np.array over topics (sorted topic IDs)}; only topics every model has."""
    import numpy as np
    piv = per_topic_df.pivot_table(index="topic_id", columns="model", values=metric)
    if topics is not None:
        piv = piv.reindex(topics)
    piv = piv[[m for m in models if m in piv.columns]].dropna()
    return list(piv.index), {m: piv[m].to_numpy(dtype=float) for m in piv.columns}
