"""Question B (masterplan 4.5): in each of the topic resamples, rank the six models by mean AP (exact ties share
the better rank); P(ranked first) and a 95% rank interval per model, overall and per cell."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from observer_eval.eval.stats import bootstrap_indices


def rank_probabilities(vectors: dict, idx) -> list[dict]:
    models = list(vectors)
    if not models:
        return []
    mat = np.stack([vectors[m] for m in models])          # models x topics
    means = mat[:, idx].mean(axis=2)                       # models x B
    ranks = np.vstack([rankdata(-means[:, b], method="min") for b in range(means.shape[1])])  # B x models
    rows = []
    for j, m in enumerate(models):
        r = ranks[:, j]
        rows.append({"model": m, "p_first": float((r == 1).mean()), "rank_ci_low": float(np.percentile(r, 2.5)),
                     "rank_ci_high": float(np.percentile(r, 97.5)), "mean": float(vectors[m].mean())})
    return rows


def leaders(per_topic: pd.DataFrame, per_query: pd.DataFrame, models, metric, B, seed, topics) -> list[dict]:
    rows = []
    for dim in ("question_type", "topic_area"):
        for level, sub in per_topic.groupby(dim):
            lt = sorted(set(sub["topic_id"]))
            piv = sub.pivot_table(index="topic_id", columns="model", values=metric).reindex(lt)
            vec = {m: piv[m].to_numpy() for m in models if m in piv}
            rp = rank_probabilities(vec, bootstrap_indices(len(lt), B, seed, f"lead:{dim}:{level}"))
            if rp:
                best = max(rp, key=lambda r: r["p_first"])
                rows.append({"dimension": dim, "level": level, "leading_model": best["model"],
                             "p_first": best["p_first"], "n_topics": len(lt)})
    idx = bootstrap_indices(len(topics), B, seed)
    for w, sub in per_query.groupby("wording"):
        piv = sub.pivot_table(index="topic_id", columns="model", values=metric).reindex(topics)
        vec = {m: piv[m].to_numpy() for m in models if m in piv}
        rp = rank_probabilities(vec, idx)
        if rp:
            best = max(rp, key=lambda r: r["p_first"])
            rows.append({"dimension": "wording", "level": w, "leading_model": best["model"],
                         "p_first": best["p_first"], "n_topics": len(topics)})
    return rows


def recommendation(rank_rows, timing: dict) -> dict:
    """Models sharing the lead (their 95% rank interval includes first place); among them the fastest median
    time per query; if one model leads clearly but is much slower, both are named (masterplan 4.5)."""
    if not rank_rows:
        return {}
    lead = [r for r in rank_rows if r["rank_ci_low"] <= 1]
    timed = [r for r in lead if timing.get(r["model"], {}).get("median_ms") is not None]
    fastest = min(timed, key=lambda r: timing[r["model"]]["median_ms"]) if timed else None
    top = max(rank_rows, key=lambda r: r["p_first"])
    return {"sharing_lead": [r["model"] for r in lead], "most_often_first": top["model"],
            "most_often_first_p": top["p_first"], "recommended_fastest_of_leaders": fastest["model"] if fastest else None,
            "note": ("one model leads; give both options with the trade-off" if len(lead) == 1 and fastest
                     and fastest["model"] != top["model"] else "")}
