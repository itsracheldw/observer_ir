"""Retrieval metrics. `ranked` is a list of doc_ids (best first); `expected` maps doc_id -> grade (1 or 2).

Grades follow our labeling guideline: 2 = directly answers the query, 1 = partially relevant,
missing = not relevant.
"""
import math


def precision_at_k(ranked, expected, k=10):
    """Share of the top k that is at least partially relevant."""
    return sum(1 for d in ranked[:k] if expected.get(d, 0) >= 1) / k


def recall_at_k(ranked, expected, k=10):
    """Share of all relevant docs that appear in the top k."""
    relevant = [d for d, g in expected.items() if g >= 1]
    if not relevant:
        return 0.0
    return sum(1 for d in ranked[:k] if d in relevant) / len(relevant)


def mrr(ranked, expected):
    """1 / rank of the first highly relevant (grade 2) doc; 0 if none is retrieved."""
    for i, d in enumerate(ranked, start=1):
        if expected.get(d, 0) == 2:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, expected, k=10):
    """Graded ranking quality: 1.0 means the best possible ordering."""
    dcg = sum((2 ** expected.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(expected.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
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
