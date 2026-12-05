"""Statistics (masterplan 4.3): 95% percentile bootstrap over topics (10,000 resamples, seed 5980); paired
sign-flip randomization tests (10,000 permutations, two-sided) for the six planned comparisons with Holm
correction; the 15-pair grid as estimates; breakdowns by question type, topic area and wording."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def _seeded(seed, tag):
    return np.random.default_rng(int(hashlib.sha256(f"{seed}:{tag}".encode()).hexdigest()[:16], 16))


def bootstrap_indices(n_topics: int, B: int, seed: int, tag: str = "topics") -> np.ndarray:
    return _seeded(seed, f"bootstrap:{tag}:{n_topics}").integers(0, n_topics, size=(B, n_topics))


def mean_ci(x, idx) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sign_flip_p(d, permutations: int, seed: int, tag: str = "flip") -> float:
    """Two-sided p = (b + 1) / (permutations + 1), b = flips with |mean| >= observed |mean|."""
    d = np.asarray(d, dtype=float)
    if d.size == 0:
        return float("nan")
    obs = abs(d.mean())
    signs = _seeded(seed, f"{tag}:{d.size}").choice([-1.0, 1.0], size=(permutations, d.size))
    flipped = np.abs((signs * d).mean(axis=1))
    b = int((flipped >= obs - 1e-12).sum())
    return (b + 1) / (permutations + 1)


def holm(pvalues: dict) -> dict:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p) if not np.isnan(p) else float("nan")
        running = max(running, adj) if not np.isnan(adj) else running
        out[k] = running if not np.isnan(adj) else float("nan")
    return out


def wins_ties_losses(d, tol: float = 1e-12) -> tuple[int, int, int]:
    d = np.asarray(d, dtype=float)
    return int((d > tol).sum()), int((np.abs(d) <= tol).sum()), int((d < -tol).sum())


def summary(vectors: dict, metric: str, idx) -> list[dict]:
    rows = []
    for model, x in vectors.items():
        m, lo, hi = mean_ci(x, idx)
        rows.append({"model": model, "metric": metric, "mean": m, "ci_low": lo, "ci_high": hi, "n_topics": len(x)})
    return rows


def comparisons(vectors: dict, plan: dict, metric: str, idx, permutations: int, seed: int, alpha: float, tol):
    rows, praw = [], {}
    for cid, (a, b) in plan.items():
        if a not in vectors or b not in vectors:
            continue
        d = vectors[a] - vectors[b]
        praw[cid] = sign_flip_p(d, permutations, seed, tag=f"{metric}:{cid}")
        m, lo, hi = mean_ci(d, idx)
        w, t, l = wins_ties_losses(d, tol)
        rows.append({"id": cid, "model_a": a, "model_b": b, "metric": metric, "mean_diff": m, "ci_low": lo,
                     "ci_high": hi, "p_raw": praw[cid], "wins": w, "ties": t, "losses": l, "n_topics": len(d)})
    adj = holm(praw)
    for r in rows:
        r["p_holm"] = adj[r["id"]]
        r["significant"] = bool(r["p_holm"] < alpha)
    return rows


def pairwise_grid(vectors: dict, models, metric: str, idx) -> list[dict]:
    rows = []
    ms = [m for m in models if m in vectors]
    for i, a in enumerate(ms):
        for b in ms[i + 1:]:
            m, lo, hi = mean_ci(vectors[a] - vectors[b], idx)
            rows.append({"model_a": a, "model_b": b, "metric": metric, "mean_diff": m, "ci_low": lo, "ci_high": hi})
    return rows


def breakdowns(per_topic: pd.DataFrame, per_query: pd.DataFrame, models, metrics, B: int, seed: int,
               plan: dict, topics: list):
    """(means with CIs per dimension level and model, tested differences per level). Question type and topic
    area resample their own topics; wording resamples all topics (a topic's five wordings together)."""
    rows, diffs = [], []
    for dim in ("question_type", "topic_area"):
        for level, sub in per_topic.groupby(dim):
            lt = sorted(set(sub["topic_id"]))
            idx = bootstrap_indices(len(lt), B, seed, tag=f"{dim}:{level}")
            for metric in metrics:
                piv = sub.pivot_table(index="topic_id", columns="model", values=metric).reindex(lt)
                for m in models:
                    if m in piv:
                        mean, lo, hi = mean_ci(piv[m].to_numpy(), idx)
                        rows.append({"dimension": dim, "level": level, "model": m, "metric": metric, "mean": mean,
                                     "ci_low": lo, "ci_high": hi, "n_topics": len(lt)})
                if metric == metrics[0]:
                    for cid, (a, b) in plan.items():
                        if a in piv and b in piv:
                            mean, lo, hi = mean_ci((piv[a] - piv[b]).to_numpy(), idx)
                            diffs.append({"id": cid, "dimension": dim, "level": level, "mean_diff": mean,
                                          "ci_low": lo, "ci_high": hi, "n_topics": len(lt)})
    idx = bootstrap_indices(len(topics), B, seed)
    for w, sub in per_query.groupby("wording"):
        for metric in metrics:
            piv = sub.pivot_table(index="topic_id", columns="model", values=metric).reindex(topics)
            for m in models:
                if m in piv:
                    mean, lo, hi = mean_ci(piv[m].to_numpy(), idx)
                    rows.append({"dimension": "wording", "level": w, "model": m, "metric": metric, "mean": mean,
                                 "ci_low": lo, "ci_high": hi, "n_topics": len(topics)})
            if metric == metrics[0]:
                for cid, (a, b) in plan.items():
                    if a in piv and b in piv:
                        mean, lo, hi = mean_ci((piv[a] - piv[b]).to_numpy(), idx)
                        diffs.append({"id": cid, "dimension": "wording", "level": w, "mean_diff": mean,
                                      "ci_low": lo, "ci_high": hi, "n_topics": len(topics)})
    return rows, diffs


def wording_drops(per_query: pd.DataFrame, models, metric: str, B: int, seed: int, topics: list):
    """Each model's drop from clinical wording to each other wording, paired by topic, with intervals."""
    idx = bootstrap_indices(len(topics), B, seed)
    piv = per_query.pivot_table(index="topic_id", columns=["model", "wording"], values=metric).reindex(topics)
    rows = []
    for m in models:
        if (m, "clinical") not in piv:
            continue
        for w in sorted({c[1] for c in piv.columns if c[0] == m} - {"clinical"}):
            d = (piv[(m, w)] - piv[(m, "clinical")]).to_numpy()
            mean, lo, hi = mean_ci(d, idx)
            rows.append({"model": m, "wording": w, "metric": metric, "change_from_clinical": mean,
                         "ci_low": lo, "ci_high": hi, "n_topics": len(topics)})
    return rows
