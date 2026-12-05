"""Ranking metrics on condensed lists (masterplan 4.1). `rels` is the relevance (1/0) of the condensed ranking,
best first; R = number of relevant visits. Also a vectorized version for the random baseline, and the
ir-measures cross-check (any disagreement stops the run)."""
from __future__ import annotations

import math

import numpy as np

METRICS = ["AP", "nDCG@10", "R-prec", "P@10", "R@10", "R@50", "RR"]
IRM_NAMES = {"AP": "AP", "nDCG@10": "nDCG@10", "R-prec": "Rprec", "P@10": "P@10", "R@10": "R@10",
             "R@50": "R@50", "RR": "RR"}


def metrics_for(rels, R: int) -> dict:
    r = np.asarray(rels, dtype=float)
    if R <= 0:
        raise ValueError("metrics need at least one relevant visit")
    ranks = np.arange(1, len(r) + 1)
    hits = np.cumsum(r)
    ap = float((hits / ranks * r).sum() / R)
    disc = 1.0 / np.log2(np.arange(2, 12))
    dcg = float((r[:10] * disc[: len(r[:10])]).sum())
    idcg = float(disc[: min(R, 10)].sum())
    first = np.flatnonzero(r)
    return {"AP": ap, "nDCG@10": dcg / idcg, "R-prec": float(r[:R].sum() / R), "P@10": float(r[:10].sum() / 10),
            "R@10": float(r[:10].sum() / R), "R@50": float(r[:50].sum() / R),
            "RR": float(1.0 / (first[0] + 1)) if first.size else 0.0}


def metrics_matrix(rel_matrix: np.ndarray, R: int) -> dict:
    """The same metrics for every row of an (S x n) relevance matrix (random shuffles)."""
    m = np.asarray(rel_matrix, dtype=float)
    S, n = m.shape
    ranks = np.arange(1, n + 1)
    hits = np.cumsum(m, axis=1)
    ap = (hits / ranks * m).sum(axis=1) / R
    k = min(10, n)
    disc = 1.0 / np.log2(np.arange(2, 2 + k))
    idcg = (1.0 / np.log2(np.arange(2, 2 + min(R, 10)))).sum()
    ndcg = (m[:, :k] * disc).sum(axis=1) / idcg
    rr = np.where(m.any(axis=1), 1.0 / (np.argmax(m, axis=1) + 1), 0.0)
    return {"AP": ap, "nDCG@10": ndcg, "R-prec": m[:, :R].sum(axis=1) / R, "P@10": m[:, :10].sum(axis=1) / 10,
            "R@10": m[:, :10].sum(axis=1) / R, "R@50": m[:, :50].sum(axis=1) / R, "RR": rr}


def ir_measures_check(condensed: dict, metric_rows: dict, tol: float = 1e-9) -> dict:
    """condensed: {(model, qid): (ranked visits, labels {visit: 0/1})}; metric_rows: {(model, qid): {metric: v}}.
    Recomputes every metric with ir-measures (scores = -rank, so tie handling can't differ) and raises if any
    value differs by more than tol. Returns {'checked': n, 'max_diff': d}."""
    import ir_measures
    from ir_measures import Qrel, ScoredDoc
    measures = [ir_measures.parse_measure(IRM_NAMES[m]) for m in METRICS]
    max_diff, checked = 0.0, 0
    by_model: dict = {}
    for (model, qid), v in condensed.items():
        by_model.setdefault(model, {})[qid] = v
    for model, queries in by_model.items():
        qrels = [Qrel(q, str(v), int(l)) for q, (_, labels) in queries.items() for v, l in labels.items()]
        run = [ScoredDoc(q, str(v), -float(i)) for q, (order, _) in queries.items() for i, v in enumerate(order, 1)]
        for res in ir_measures.iter_calc(measures, qrels, run):
            name = next(k for k, val in IRM_NAMES.items() if ir_measures.parse_measure(val) == res.measure)
            mine = metric_rows[(model, res.query_id)][name]
            d = abs(mine - float(res.value))
            checked += 1
            if d > tol and not (math.isnan(mine) and math.isnan(res.value)):
                raise RuntimeError(f"metric check failed: {model} {res.query_id} {name} differs from ir-measures "
                                   f"by {d:.3g}; the analysis stops until this is explained")
            max_diff = max(max_diff, d)
    return {"checked": checked, "max_diff": max_diff}
