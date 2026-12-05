"""Random baseline (masterplan 4.1): the mean of each metric over 1,000 random orders of each query's condensed
list (seed 5980), and per topic the 2.5th-97.5th percentile range of the topic score over the same shuffles."""
from __future__ import annotations

import hashlib

import numpy as np

from observer_eval.eval.metrics import METRICS, metrics_matrix


def _rng(seed, key):
    return np.random.default_rng(int(hashlib.sha256(f"{seed}:random:{key}".encode()).hexdigest()[:16], 16))


def random_baseline(condensed_by_query: dict, query_topic: dict, shuffles: int, seed: int):
    """condensed_by_query: {qid: (visits, rel dict, R)}. Returns ({qid: {metric: mean}},
    {topic: {metric: (low, high)}}, {topic: {metric: mean}})."""
    per_query, samples = {}, {}
    for qid, (visits, rel, R) in condensed_by_query.items():
        if R == 0:
            continue
        r = np.array([rel[v] for v in visits], dtype=float)
        rng = _rng(seed, qid)
        mat = np.stack([rng.permutation(r) for _ in range(shuffles)]) if len(r) else np.zeros((shuffles, 0))
        vals = metrics_matrix(mat, R)
        per_query[qid] = {m: float(vals[m].mean()) for m in METRICS}
        samples[qid] = vals
    by_topic: dict = {}
    for qid, vals in samples.items():
        by_topic.setdefault(query_topic[qid], []).append(vals)
    ranges, means = {}, {}
    for t, lst in by_topic.items():
        ranges[t], means[t] = {}, {}
        for m in METRICS:
            topic_scores = np.mean([v[m] for v in lst], axis=0)
            ranges[t][m] = (float(np.percentile(topic_scores, 2.5)), float(np.percentile(topic_scores, 97.5)))
            means[t][m] = float(topic_scores.mean())
    return per_query, ranges, means
