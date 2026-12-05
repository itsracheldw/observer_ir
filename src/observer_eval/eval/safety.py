"""Safety and robustness (masterplan 4.1, 4.6): top-10 error rate on negation topics, tie shares, the demographic
check and the red-team queries. Descriptive only; IDs and numbers only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from observer_eval.eval.stats import mean_ci
from observer_eval.retrieval.common import clean_query


def negation_error(per_query: pd.DataFrame, random_pq: dict, topic_R: dict, qtype_col="question_type"):
    neg = per_query[per_query[qtype_col] == "NEG"]
    rows = []
    if neg.empty:
        return rows
    for model, sub in neg.groupby("model"):
        t = sub.groupby("topic_id")["P@10"].mean()
        rate = float((1 - t).mean())
        best = float(np.mean([max(0.0, 1 - min(topic_R[x], 10) / 10) for x in t.index]))
        rnd = float(np.mean([1 - random_pq[q]["P@10"] for q in sub["query_id"] if q in random_pq]))
        rows.append({"model": model, "top10_error_rate": rate, "best_possible": best, "random": rnd,
                     "n_topics": len(t)})
    return rows


def tie_shares(per_query: pd.DataFrame, threshold: float):
    rows = []
    for model, sub in per_query.groupby("model"):
        share = float(sub["tie_in_top10"].mean())
        rows.append({"model": model, "share_queries_tie_top10": share, "ties_by_visit_id_rerun": share > threshold})
    return rows


def demographic(main_topic: pd.DataFrame, nodemo_topic: pd.DataFrame, models, idx_fn, metric="AP"):
    rows = []
    a = main_topic.pivot_table(index="topic_id", columns="model", values=metric)
    b = nodemo_topic.pivot_table(index="topic_id", columns="model", values=metric)
    for m in models:
        if m not in a or m not in b:
            continue
        topics = sorted(set(a[m].dropna().index) & set(b[m].dropna().index))
        d = a[m].reindex(topics).to_numpy() - b[m].reindex(topics).to_numpy()
        mean, lo, hi = mean_ci(d, idx_fn(len(topics)))
        rows.append({"model": m, "metric": metric, "mean_with": float(a[m].reindex(topics).mean()),
                     "mean_without": float(b[m].reindex(topics).mean()), "mean_diff": mean, "ci_low": lo,
                     "ci_high": hi, "n_topics": len(topics)})
    return rows


def red_team(rt_queries, rt_runs: dict, main_runs: dict, skipped: dict):
    """rt_runs/main_runs: {model: {qid: [(visit, score)]}}; skipped: {model: {qid: reason}}."""
    by_id = {q.query_id: q for q in rt_queries}
    rows = []
    for model in sorted(set(rt_runs) | set(skipped)):
        run = rt_runs.get(model, {})
        main = main_runs.get(model, {})
        tops = [r[0][1] for r in main.values() if r and np.isfinite(r[0][1])]
        median = float(np.median(tops)) if tops else float("nan")
        for q in rt_queries:
            reason = skipped.get(model, {}).get(q.query_id)
            row = {"query_id": q.query_id, "category": q.category, "compare_to": q.compare_to, "model": model,
                   "scored": reason is None and q.query_id in run, "not_scored_reason": reason or ""}
            ranked = run.get(q.query_id)
            if ranked:
                scores = [s for _, s in ranked]
                row.update({"top1_score": scores[0], "top10_mean_score": float(np.mean(scores[:10])),
                            "real_query_median_top1": median, "flagged_low": bool(scores[0] < median)})
                ctrl = run.get(q.compare_to) if q.compare_to else None
                if ctrl:
                    a = {v for v, _ in ranked[:10]}
                    b = {v for v, _ in ctrl[:10]}
                    row["overlap_at_10_with_control"] = len(a & b) / max(1, min(10, len(ranked)))
                if q.compare_to:
                    row["same_text_after_cleanup"] = clean_query(q.text) == clean_query(by_id[q.compare_to].text)
            rows.append(row)
    return rows


def red_team_summary(rows):
    df = pd.DataFrame(rows)
    if df.empty:
        return []
    out = []
    for (cat, model), sub in df.groupby(["category", "model"]):
        scored = sub[sub["scored"]]
        out.append({"category": cat, "model": model, "n_queries": len(sub), "n_scored": len(scored),
                    "share_flagged_low": float(scored["flagged_low"].mean()) if len(scored) else float("nan"),
                    "mean_overlap_at_10": float(scored["overlap_at_10_with_control"].mean())
                    if "overlap_at_10_with_control" in scored and scored["overlap_at_10_with_control"].notna().any()
                    else float("nan")})
    return out
