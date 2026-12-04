"""Shared ranking steps: MaxP, the seeded tie order, reciprocal rank fusion and TREC run files (protocol 3.1, 3.2).

Every model produces passage scores, turns them into visit scores with MaxP, and ranks all visits with the same
tie-breaking order, so models differ only in how they score.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np

from pipeline import config


def maxp(passages, scores):
    """Visit score = its best passage's score (Dai & Callan, 2019). `scores` is aligned with `passages`."""
    best = {}
    for p, s in zip(passages, scores):
        s = float(s)
        if p.visit not in best or s > best[p.visit]:
            best[p.visit] = s
    return best


def tie_order(query_ids, visits, seed=config.SEED):
    """{query_id: {visit: position}}: one random order of the visits per query, drawn from one generator seeded with
    `seed`, in the order the queries are given (the query file's order), and shared by every model."""
    rng = np.random.default_rng(seed)
    visits = sorted(visits)
    out = {}
    for q in query_ids:
        perm = rng.permutation(len(visits))
        out[q] = {visits[i]: pos for pos, i in enumerate(perm)}
    return out


def rank(scores, ties, before_ties=None):
    """Visits sorted best first: by score (higher first), then by `before_ties` (a {visit: rank} of another model,
    lower first; S5 uses S4's), then by the shared random order `ties` ({visit: position})."""
    def key(v):
        return (-scores[v], before_ties[v] if before_ties else 0, ties[v])
    return sorted(scores, key=key)


def rank_by_visit_id(scores):
    """The sensitivity order of section 4.4: ties broken by visit ID instead of the random order."""
    return sorted(scores, key=lambda v: (-scores[v], v))


def ranks(order):
    """{visit: 1-based rank} from a ranked list."""
    return {v: i for i, v in enumerate(order, 1)}


def rrf(rank_lists, k=config.RRF_K):
    """Reciprocal rank fusion (Cormack, Clarke & Buttcher, 2009): score = sum over the rankings of 1 / (k + rank)."""
    out = defaultdict(float)
    for order in rank_lists:
        for r, v in enumerate(order, 1):
            out[v] += 1.0 / (k + r)
    return dict(out)


def has_tie_in_top(order, scores, k=config.CUTOFF):
    """True if any of the top k visits shares its exact score with another visit (in or out of the top k)."""
    top = {scores[v] for v in order[:k]}
    counts = defaultdict(int)
    for s in scores.values():
        counts[s] += 1
    return any(counts[s] > 1 for s in top)


# ---------------------------------------------------------------- TREC run files


def write_run(path, rankings, scores, tag):
    """Standard TREC run format, one line per (query, visit): `qid Q0 visit rank score tag`. Visit IDs only.

    The rank column holds the shared tie order; the score column keeps exact ties. trec_eval re-sorts by score and
    breaks ties its own way, so never score these files with trec_eval directly: read them with read_run, which keeps
    the rank order (eval/scoring.py passes -rank to ir-measures for this reason)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for q, order in rankings.items():
            for r, v in enumerate(order, 1):
                fh.write(f"{q} Q0 {v} {r} {scores[q][v]:.10g} {tag}\n")


def read_run(path):
    """{qid: [visit, ...]} in the file's rank order (the rank column, not the score, so tie order is kept), and
    {qid: {visit: score}}."""
    rows = defaultdict(list)
    scores = defaultdict(dict)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            q, _, v, r, s, _ = line.split()
            rows[q].append((int(r), int(v)))
            scores[q][int(v)] = float(s)
    return {q: [v for _, v in sorted(lst)] for q, lst in rows.items()}, dict(scores)
