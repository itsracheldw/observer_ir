"""Required sensitivity checks (protocol 4.4; docs/OUTPUTS.md section 6): do the conclusions change?

Variants, each re-scored from the same run files:
- unsure_as_relevant / unsure_as_not_relevant: unsure labels counted as 1 / 0 instead of removed;
- no_one_relevant_topics: without the topics that have exactly one relevant visit (read from the labels);
- ties_by_visit_id: each ranking re-sorted by score with ties broken by visit ID instead of the random order (S5's
  ties by S4's rank are re-sorted the same way; protocol 3.1). Reported for every model; the ones it is required for
  are those ties.csv flags.

The metric check (each table repeated with nDCG@10 and R-prec) is in summary.csv and comparisons.csv already.
"""
from pathlib import Path

from eval import scoring, stats
from pipeline import config
from pipeline.ranking import rank_by_visit_id

VARIANTS = ("unsure_as_relevant", "unsure_as_not_relevant", "no_one_relevant_topics", "ties_by_visit_id")


def relabel(labels, unsure_to):
    return {q: {v: (unsure_to if g == -1 else g) for v, g in lab.items()} for q, lab in labels.items()}


def one_relevant_topics(queries, labels):
    first = {}
    for q in queries:
        first.setdefault(q.topic_id, q.query_id)
    return sorted(t for t, qid in first.items() if sum(g == 1 for g in labels[qid].values()) == 1)


def by_visit_id(runs):
    return {m: ({q: rank_by_visit_id(s) for q, s in scores.items()}, scores) for m, (_, scores) in runs.items()}


def variant_rows(variant, runs, queries, labels):
    """Per-query rows (no random row) for one variant."""
    exclude = list(scoring.excluded_topics(queries, labels))
    if variant == "unsure_as_relevant":
        labels = relabel(labels, 1)
        exclude = scoring.excluded_topics(queries, labels)
    elif variant == "unsure_as_not_relevant":
        labels = relabel(labels, 0)
    elif variant == "no_one_relevant_topics":
        exclude += one_relevant_topics(queries, labels)
    elif variant == "ties_by_visit_id":
        runs = by_visit_id(runs)
    return scoring.per_query(runs, queries, labels, None, exclude)


def run_sensitivity(runs, queries, labels, main_comparisons, out_dir=None):
    """Write sensitivity/summary.csv and conclusions.csv. `main_comparisons` are the main comparisons.csv rows."""
    main = {r["id"]: r for r in main_comparisons if r["metric"] == config.PRIMARY_METRIC}
    summary_rows, conclusion_rows = [], []
    for variant in VARIANTS:
        rows = variant_rows(variant, runs, queries, labels)
        if not rows:
            continue
        ts = stats.TopicScores(rows)
        idx = stats.resamples(len(ts.topics))
        for r in stats.summary(ts, idx):
            summary_rows.append({"variant": variant, **r})
        for r in stats.comparisons(ts, idx, metrics=(config.PRIMARY_METRIC,)):
            m = main.get(r["id"])
            same = None
            if m is not None:
                same = (r["significant"] == m["significant"]) and ((r["mean_diff"] > 0) == (m["mean_diff"] > 0))
            conclusion_rows.append({"variant": variant, "comparison_id": r["id"], "mean_diff": r["mean_diff"],
                                    "p_holm": r["p_holm"], "same_conclusion_as_main": same})
    out = Path(out_dir or config.REPORTS_DIR / "sensitivity")
    scoring.write_rows(out / "summary.csv", summary_rows,
                       ["variant", "model", "metric", "mean", "ci_low", "ci_high", "n_topics"])
    scoring.write_rows(out / "conclusions.csv", conclusion_rows,
                       ["variant", "comparison_id", "mean_diff", "p_holm", "same_conclusion_as_main"])
    return summary_rows, conclusion_rows
