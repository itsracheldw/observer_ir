"""Retrieval metrics (protocol 4.1), the hand-written check on ir-measures (protocol 3.5).

`ranked` is a list of visit IDs, best first; `expected` maps visit ID -> 1 for every relevant visit (anything else
counts as not relevant). R is the number of relevant visits. Unsure visits are removed first with `condense`, so a
model is neither rewarded nor penalized for them (condensed lists, Sakai 2007).

A topic with no relevant visit is excluded before scoring (protocol 2.4); the functions return 0.0 for R = 0 rather
than fail.
"""
import math


def condense(ranked, labels):
    """Drop the visits labeled unsure (-1) from a ranking. `labels` maps visit ID -> 1, 0 or -1 (as int or str).
    Returns (condensed ranking, expected) where expected maps each relevant visit to 1."""
    lab = {v: int(g) for v, g in labels.items()}
    return [v for v in ranked if lab.get(v, 0) != -1], {v: 1 for v, g in lab.items() if g == 1}


def _relevant(expected):
    return {d for d, g in expected.items() if g == 1}


def precision_at_k(ranked, expected, k=10):
    """Share of the top k that is relevant (always divided by k, as trec_eval does)."""
    rel = _relevant(expected)
    return sum(1 for d in ranked[:k] if d in rel) / k


def recall_at_k(ranked, expected, k=10):
    """Share of all relevant visits that appear in the top k."""
    rel = _relevant(expected)
    if not rel:
        return 0.0
    return sum(1 for d in ranked[:k] if d in rel) / len(rel)


def reciprocal_rank(ranked, expected):
    """1 / rank of the first relevant visit; 0 if none is ranked."""
    rel = _relevant(expected)
    for i, d in enumerate(ranked, start=1):
        if d in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, expected, k=10):
    """Binary nDCG@k: log2(rank + 1) discount, ideal DCG over min(R, k) relevant visits."""
    rel = _relevant(expected)
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in rel)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / idcg if idcg else 0.0


def average_precision(ranked, expected):
    """Primary metric: the mean over the R relevant visits of the precision at each one's rank. A relevant visit that
    is not ranked adds 0 (it can't happen here: every model ranks all 104 visits)."""
    rel = _relevant(expected)
    if not rel:
        return 0.0
    hits, total = 0, 0.0
    for i, d in enumerate(ranked, start=1):
        if d in rel:
            hits += 1
            total += hits / i
    return total / len(rel)


def r_precision(ranked, expected):
    """Precision at rank R."""
    rel = _relevant(expected)
    if not rel:
        return 0.0
    return sum(1 for d in ranked[:len(rel)] if d in rel) / len(rel)


def score_query(ranked, expected):
    """Every metric of protocol 4.1 for one query, under the names used in every output file (config.METRICS)."""
    return {
        "AP": average_precision(ranked, expected),
        "nDCG@10": ndcg_at_k(ranked, expected, 10),
        "R-prec": r_precision(ranked, expected),
        "P@10": precision_at_k(ranked, expected, 10),
        "R@10": recall_at_k(ranked, expected, 10),
        "R@50": recall_at_k(ranked, expected, 50),
        "RR": reciprocal_rank(ranked, expected),
    }


def aggregate(per_query_scores):
    """Average across queries for each metric."""
    if not per_query_scores:
        return {}
    keys = per_query_scores[0].keys()
    return {k: sum(s[k] for s in per_query_scores) / len(per_query_scores) for k in keys}
