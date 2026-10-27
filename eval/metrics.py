"""Retrieval metrics. `ranked` is a list of doc_ids (best first); `expected` maps doc_id -> 1 for every relevant visit.

Relevance is binary: 1 = the visit answers the query, missing (0) = it doesn't.
"""
import math


def precision_at_k(ranked, expected, k=10):
    """Share of the top k that is relevant."""
    return sum(1 for d in ranked[:k] if expected.get(d, 0) == 1) / k


def recall_at_k(ranked, expected, k=10):
    """Share of all relevant docs that appear in the top k."""
    relevant = [d for d, g in expected.items() if g == 1]
    if not relevant:
        return 0.0
    return sum(1 for d in ranked[:k] if d in relevant) / len(relevant)


def mrr(ranked, expected):
    """1 / rank of the first relevant doc; 0 if none is retrieved."""
    for i, d in enumerate(ranked, start=1):
        if expected.get(d, 0) == 1:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, expected, k=10):
    """Binary ranking quality: relevant visits near the top score higher; 1.0 means every top slot is relevant."""
    dcg = sum(expected.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    n_rel = min(sum(1 for g in expected.values() if g == 1), k)
    idcg = sum(1 / math.log2(i + 2) for i in range(n_rel))
    return dcg / idcg if idcg else 0.0


def score_example(ranked, expected):
    """Return a dict of metric -> value for one query."""
    return {
        "P@10": precision_at_k(ranked, expected, 10),
        "Recall@10": recall_at_k(ranked, expected, 10),
        "MRR": mrr(ranked, expected),
        "nDCG@10": ndcg_at_k(ranked, expected, 10),
    }


def aggregate(per_example_scores):
    """Average across examples for each metric."""
    if not per_example_scores:
        return {}
    keys = per_example_scores[0].keys()
    return {k: sum(s[k] for s in per_example_scores) / len(per_example_scores) for k in keys}
