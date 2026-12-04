"""Safety and robustness files (protocol 3.1, 4.1, 4.6; docs/OUTPUTS.md section 6). Descriptive only: nothing here
is a test or changes a C1-C5 result.

- negation_false_hits.csv: share of the top 10 marked not relevant, on the negation-type topics.
- ties.csv: share of queries with a tie inside the top 10, per model, and whether the ID-order rerun is needed.
- demographics.csv: each main model's score with and without the demographic columns (nodemo_<model>.run).
- red_team.csv, red_team_summary.csv: top scores, flagged-low and overlap with the control query.

Numbers and IDs only.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.scoring import write_rows
from eval.stats import interval
from pipeline import config
from pipeline.queries import clean


def negation_false_hits(ts, labels, queries):
    """Per main model: mean over the negation topics of 1 - P@10 (condensed lists), beside the best possible rate
    (1 - min(R, 10) / 10) and the random baseline's rate."""
    topics = [t for t in ts.topics if t.startswith(config.PREDICTION_TYPES["negation"])
              or ts.info[t][0] == config.NEGATION_CATEGORY]
    if not topics:
        return []
    first = {}
    for q in queries:
        first.setdefault(q.topic_id, q.query_id)
    best = float(np.mean([1 - min(sum(g == 1 for g in labels[first[t]].values()), config.CUTOFF) / config.CUTOFF
                          for t in topics]))
    rand = 1 - float(np.nanmean(ts.vector("random", "P@10", topics))) if ts.has("random") else None
    rows = []
    for m in config.MAIN_MODELS:
        if ts.has(m):
            rows.append({"model": m, "false_hit_rate": 1 - float(np.mean(ts.vector(m, "P@10", topics))),
                         "best_possible": best, "random": rand, "n_topics": len(topics)})
    return rows


def ties(query_rows):
    """Per model: share of its queries with a tie inside the top 10; the ID-order rerun is needed above 10%."""
    by_model = defaultdict(list)
    for r in query_rows:
        if r["model"] != "random":
            by_model[r["model"]].append(bool(r["tie_in_top10"]))
    return [{"model": m, "share_queries_tie_top10": float(np.mean(v)),
             "id_order_rerun_needed": float(np.mean(v)) > config.TIE_SHARE_TRIGGER} for m, v in by_model.items()]


def demographics(ts_with, ts_without, idx, metrics=(config.PRIMARY_METRIC,)):
    """Per main model in both: mean with and without the demographic columns, and the paired difference (with -
    without) with its topic bootstrap interval. `idx` resamples the topics both share."""
    rows = []
    for m in config.MAIN_MODELS:
        if not (ts_with.has(m) and ts_without.has(m)):
            continue
        for metric in metrics:
            a, b = ts_with.vector(m, metric), ts_without.vector(m, metric, ts_with.topics)
            mean, lo, hi = interval(a - b, idx)
            rows.append({"model": m, "metric": metric, "mean_with": float(a.mean()), "mean_without": float(b.mean()),
                         "mean_diff": mean, "ci_low": lo, "ci_high": hi})
    return rows


# ---------------------------------------------------------------- red team


def load_red_team_rows(path=None):
    path = Path(path or config.RED_TEAM_CSV)
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return [{k: (v or "").strip() if k != "query" else (v or "") for k, v in r.items()}
                for r in csv.DictReader(fh)]


def top_scores(order, scores):
    top = [scores[v] for v in order[:config.CUTOFF]]
    return top[0], float(np.mean(top))


def red_team(rt_rows, rt_runs, main_runs):
    """red_team.csv rows. `rt_runs` / `main_runs`: {model: (orders, scores)} of the red-team and the 200 real
    queries."""
    by_id = {r["query_id"]: r for r in rt_rows}
    rows = []
    for m in config.MAIN_MODELS:
        if m not in rt_runs or m not in main_runs:
            continue
        orders, scores = rt_runs[m]
        real_top1 = [top_scores(o, main_runs[m][1][q])[0] for q, o in main_runs[m][0].items()]
        median = float(np.median(real_top1))
        for r in rt_rows:
            q = r["query_id"]
            if q not in orders:
                continue
            top1, top10 = top_scores(orders[q], scores[q])
            ctrl = r.get("compare_to") or ""
            overlap = same = ""
            if ctrl and ctrl in orders:
                overlap = len(set(orders[q][:config.CUTOFF]) & set(orders[ctrl][:config.CUTOFF])) / config.CUTOFF
            if ctrl and ctrl in by_id:
                same = clean(r["query"]) == clean(by_id[ctrl]["query"])
            rows.append({"query_id": q, "category": r.get("category", ""), "compare_to": ctrl, "model": m,
                         "top1_score": top1, "top10_mean_score": top10, "real_query_median_top1": median,
                         "flagged_low": top1 < median, "overlap_at_10_with_control": overlap,
                         "same_text_after_cleanup": same})
    return rows


def red_team_summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["category"], r["model"])].append(r)
    out = []
    for (cat, m), rs in sorted(groups.items()):
        ov = [r["overlap_at_10_with_control"] for r in rs if r["overlap_at_10_with_control"] != ""]
        out.append({"category": cat, "model": m, "n_queries": len(rs),
                    "share_flagged_low": float(np.mean([r["flagged_low"] for r in rs])),
                    "mean_overlap_at_10": float(np.mean(ov)) if ov else ""})
    return out


def write_safety(out_dir, neg, tie_rows, demo, rt, rt_sum):
    out = Path(out_dir)
    paths = []
    if neg:
        paths.append(write_rows(out / "negation_false_hits.csv", neg,
                                ["model", "false_hit_rate", "best_possible", "random", "n_topics"]))
    if tie_rows:
        paths.append(write_rows(out / "ties.csv", tie_rows,
                                ["model", "share_queries_tie_top10", "id_order_rerun_needed"]))
    if demo:
        paths.append(write_rows(out / "demographics.csv", demo,
                                ["model", "metric", "mean_with", "mean_without", "mean_diff", "ci_low", "ci_high"]))
    if rt:
        paths.append(write_rows(out / "red_team.csv", rt,
                                ["query_id", "category", "compare_to", "model", "top1_score", "top10_mean_score",
                                 "real_query_median_top1", "flagged_low", "overlap_at_10_with_control",
                                 "same_text_after_cleanup"]))
        paths.append(write_rows(out / "red_team_summary.csv", rt_sum,
                                ["category", "model", "n_queries", "share_flagged_low", "mean_overlap_at_10"]))
    return paths
