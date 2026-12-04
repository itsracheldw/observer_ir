"""Condensed lists (masterplan 4.1; Sakai, 2007): unsure (-1) visits are removed from a ranking before scoring.
Topics with no relevant visit are excluded; topics with one relevant visit are kept and flagged."""
from __future__ import annotations


def condense(order, labels: dict, unsure_as=None):
    """(condensed ranked visits, {visit: 0/1}, R). unsure_as: None = remove (main), 1 or 0 = sensitivity."""
    out, rel = [], {}
    for v in order:
        lab = labels.get(v)
        if lab is None:
            continue                       # a visit the label file does not cover is not judged
        if lab == -1:
            if unsure_as is None:
                continue
            lab = unsure_as
        out.append(v)
        rel[v] = 1 if lab == 1 else 0
    return out, rel, sum(rel.values())


def topic_status(queries, labels: dict, unsure_as=None):
    """({topic: R of its clinical wording}, excluded topics (R = 0), one-relevant topics)."""
    R = {}
    for q in queries:
        lab = labels.get(q.query_id, {})
        r = sum(1 for v in lab.values() if v == 1 or (v == -1 and unsure_as == 1))
        R.setdefault(q.topic_id, r)
    excluded = sorted(t for t, r in R.items() if r == 0)
    one = sorted(t for t, r in R.items() if r == 1)
    return R, excluded, one
