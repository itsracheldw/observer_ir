"""Intervals, the planned tests, breakdowns and the prediction checks (protocol 1.4, 4.2, 4.3; docs/OUTPUTS.md
sections 4 and 5).

- The unit is the topic: a topic's score is the mean of its 5 wordings (protocol 4.2).
- Intervals: 95% percentile bootstrap over topics, 10,000 resamples, seed 5980. One resample matrix is drawn and
  shared by every model and metric, so paired differences use the same resamples. Wording means resample a topic's 5
  wordings together (the same topic indices); a question type or topic area resamples its own topics.
- C1-C5: paired randomization test on per-topic differences (sign flips, 10,000 permutations, two-sided; Smucker,
  Allan & Carterette, 2007), p = (b + 1) / (permutations + 1) so it is never 0; Holm across the 5. The confirmatory
  family is AP; the same tests on nDCG@10 and R-prec are the metric sensitivity check (protocol 4.4), each metric
  with its own Holm correction.
- All 10 pairs of the main models: estimates and intervals only, no p-values.

Numbers only.
"""
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from pipeline import config

SENSITIVITY_METRICS = ("nDCG@10", "R-prec")


# ---------------------------------------------------------------- arrays


class TopicScores:
    """Per-topic and per-query scores in arrays, topics sorted. `query_rows` come from eval/scoring.per_query.

    Only a model with a score for every query of every topic counts (`models`); a model with gaps (a partial run, a
    leftover smoke-run file) is listed in `incomplete` and left out of every table, so a missing topic can never turn
    into a NaN that a test reads as significant."""

    def __init__(self, query_rows):
        self.topics = sorted({r["topic_id"] for r in query_rows})
        queries = {(r["topic_id"], r["query_id"]) for r in query_rows}
        have = defaultdict(set)
        for r in query_rows:
            have[r["model"]].add((r["topic_id"], r["query_id"]))
        self.models = sorted(m for m, q in have.items() if q == queries)
        self.incomplete = sorted(m for m, q in have.items() if q != queries)
        self.info = {}
        cells = defaultdict(list)
        self.by_wording = defaultdict(dict)        # (model, metric, wording) -> {topic: score}
        for r in query_rows:
            self.info[r["topic_id"]] = (r["question_type"], r["topic_area"])
            for m in config.METRICS:
                cells[(r["model"], m, r["topic_id"])].append(r[m])
                self.by_wording[(r["model"], m, r["wording"])][r["topic_id"]] = r[m]
        self.cells = {k: float(np.mean(v)) for k, v in cells.items()}

    def vector(self, model, metric, topics=None):
        """Per-topic scores in `topics` order (default all), NaN where a model has no score."""
        return np.array([self.cells.get((model, metric, t), np.nan) for t in (topics or self.topics)])

    def wording_vector(self, model, metric, wording):
        d = self.by_wording.get((model, metric, wording), {})
        return np.array([d.get(t, np.nan) for t in self.topics])

    def has(self, model):
        return model in self.models

    def level_topics(self, dimension):
        """{level: [topics]} for question_type or topic_area."""
        k = 0 if dimension == "question_type" else 1
        out = defaultdict(list)
        for t in self.topics:
            out[self.info[t][k]].append(t)
        return dict(out)


def resamples(n, b=None, seed=config.SEED):
    """b x n topic indices drawn with replacement (b: config.BOOTSTRAP_RESAMPLES)."""
    return np.random.default_rng(seed).integers(0, n, size=(b or config.BOOTSTRAP_RESAMPLES, n))


def interval(values, idx):
    """(mean, 2.5th, 97.5th percentile) of the mean of `values` over the resamples `idx`."""
    values = np.asarray(values, dtype=float)
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sign_flip_p(diffs, permutations=None, seed=config.SEED):
    """Two-sided paired randomization test on the mean of per-topic differences (config.PERMUTATIONS)."""
    diffs = np.asarray(diffs, dtype=float)
    permutations = permutations or config.PERMUTATIONS
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(permutations, len(diffs)))
    observed = abs(diffs.mean())
    b = int(np.sum(np.abs((signs * diffs).mean(axis=1)) >= observed - 1e-12))
    return (b + 1) / (permutations + 1)


def holm(pvalues):
    """Holm-adjusted p-values, in the input order (monotone, capped at 1)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, (len(p) - i) * p[j])
        adj[j] = min(1.0, running)
    return [float(x) for x in adj]


def wins_ties_losses(diffs, tol=1e-12):
    d = np.asarray(diffs)
    return int(np.sum(d > tol)), int(np.sum(np.abs(d) <= tol)), int(np.sum(d < -tol))


# ---------------------------------------------------------------- tables


def summary(ts, idx):
    """summary.csv rows: model, metric, mean, ci_low, ci_high, n_topics."""
    rows = []
    for model in ts.models:
        for metric in config.METRICS:
            mean, lo, hi = interval(ts.vector(model, metric), idx)
            rows.append({"model": model, "metric": metric, "mean": mean, "ci_low": lo, "ci_high": hi,
                         "n_topics": len(ts.topics)})
    return rows


def breakdowns(ts, idx, seed=config.SEED):
    """breakdowns.csv rows by question_type, topic_area and wording (exploratory)."""
    rows = []
    for dimension in ("question_type", "topic_area"):
        for level, topics in sorted(ts.level_topics(dimension).items()):
            sub = resamples(len(topics), seed=seed)
            for model in ts.models:
                for metric in config.METRICS:
                    mean, lo, hi = interval(ts.vector(model, metric, topics), sub)
                    rows.append({"dimension": dimension, "level": level, "model": model, "metric": metric,
                                 "mean": mean, "ci_low": lo, "ci_high": hi, "n_topics": len(topics)})
    for wording in config.WORDINGS:
        for model in ts.models:
            for metric in config.METRICS:
                v = ts.wording_vector(model, metric, wording)
                if np.isnan(v).any():
                    continue
                mean, lo, hi = interval(v, idx)
                rows.append({"dimension": "wording", "level": wording, "model": model, "metric": metric,
                             "mean": mean, "ci_low": lo, "ci_high": hi, "n_topics": len(v)})
    return rows


def comparisons(ts, idx, metrics=(config.PRIMARY_METRIC, *SENSITIVITY_METRICS)):
    """comparisons.csv rows: C1-C5 per metric, Holm within each metric."""
    rows = []
    for metric in metrics:
        block = []
        for cid, (a, b) in config.COMPARISONS.items():
            if not (ts.has(a) and ts.has(b)):
                continue
            d = ts.vector(a, metric) - ts.vector(b, metric)
            mean, lo, hi = interval(d, idx)
            w, t, l = wins_ties_losses(d)
            block.append({"id": cid, "model_a": a, "model_b": b, "metric": metric, "mean_diff": mean,
                          "ci_low": lo, "ci_high": hi, "p_raw": sign_flip_p(d), "wins": w, "ties": t, "losses": l})
        for row, p in zip(block, holm([r["p_raw"] for r in block]) if block else []):
            row["p_holm"] = p
            row["significant"] = p < config.ALPHA
        rows += block
    return rows


def pairwise_grid(ts, idx):
    """pairwise_grid.csv rows: every pair of main models, every metric; estimates only."""
    present = [m for m in config.MAIN_MODELS if ts.has(m)]
    rows = []
    for a, b in itertools.combinations(present, 2):
        for metric in config.METRICS:
            mean, lo, hi = interval(ts.vector(a, metric) - ts.vector(b, metric), idx)
            rows.append({"model_a": a, "model_b": b, "metric": metric, "mean_diff": mean, "ci_low": lo,
                         "ci_high": hi})
    return rows


def breakdown_diffs(ts, idx, metric=config.PRIMARY_METRIC, seed=config.SEED):
    """breakdown_diffs.csv rows: C1-C5 differences within each question type, topic area and wording."""
    rows = []
    for cid, (a, b) in config.COMPARISONS.items():
        if not (ts.has(a) and ts.has(b)):
            continue
        for dimension in ("question_type", "topic_area"):
            for level, topics in sorted(ts.level_topics(dimension).items()):
                d = ts.vector(a, metric, topics) - ts.vector(b, metric, topics)
                mean, lo, hi = interval(d, resamples(len(topics), seed=seed))
                rows.append({"id": cid, "dimension": dimension, "level": level, "mean_diff": mean, "ci_low": lo,
                             "ci_high": hi, "n_topics": len(topics)})
        for wording in config.WORDINGS:
            d = ts.wording_vector(a, metric, wording) - ts.wording_vector(b, metric, wording)
            if np.isnan(d).any():
                continue
            mean, lo, hi = interval(d, idx)
            rows.append({"id": cid, "dimension": "wording", "level": wording, "mean_diff": mean, "ci_low": lo,
                         "ci_high": hi, "n_topics": len(d)})
    return rows


# ---------------------------------------------------------------- predictions (protocol 1.4)


def _prefix_topics(ts, keys):
    prefixes = tuple(config.PREDICTION_TYPES[k] for k in keys)
    inside = [t for t in ts.topics if t.startswith(prefixes)]
    return inside, [t for t in ts.topics if t not in inside]


def _mean(x):
    return float(np.mean(x)) if len(x) else None


def predictions(ts, random, metric=config.PRIMARY_METRIC):
    """predictions.json: each expectation with its numbers and `held` (None when a model it needs is missing)."""
    out = {}

    # wording: S1 and S3 lower on lay and on misspelling than on clinical
    if all(ts.has(m) for m in ("S1", "S3")):
        means = {m: {w: _mean(ts.wording_vector(m, metric, w)) for w in ("clinical", "lay", "misspelling")}
                 for m in ("S1", "S3")}
        held = all(means[m]["lay"] < means[m]["clinical"] and means[m]["misspelling"] < means[m]["clinical"]
                   for m in means)
        out["wording"] = {"metric": metric, "mean_by_wording": means, "held": held}
    else:
        out["wording"] = {"held": None, "reason": "S1 or S3 not scored"}

    # s2_negation_shorthand: S2 - S1 larger on NEG + ABB than on the rest, and on shorthand than the other wordings
    if all(ts.has(m) for m in ("S1", "S2")):
        inside, rest = _prefix_topics(ts, ("negation", "abbreviation"))
        d = dict(zip(ts.topics, ts.vector("S2", metric) - ts.vector("S1", metric)))
        gain_in, gain_rest = _mean([d[t] for t in inside]), _mean([d[t] for t in rest])
        by_w = {w: _mean(ts.wording_vector("S2", metric, w) - ts.wording_vector("S1", metric, w))
                for w in config.WORDINGS}
        others = _mean([by_w[w] for w in config.WORDINGS if w != "shorthand"])
        held = gain_in > gain_rest and by_w["shorthand"] > others
        out["s2_negation_shorthand"] = {
            "metric": metric, "topics": inside, "mean_diff_neg_abb": gain_in, "mean_diff_other_topics": gain_rest,
            "mean_diff_by_wording": by_w, "mean_diff_other_wordings": others, "held": held}
    else:
        out["s2_negation_shorthand"] = {"held": None, "reason": "S1 or S2 not scored"}

    # s5_long_inferential: S5 - S4 larger on LNL + INF than on the rest
    if all(ts.has(m) for m in ("S4", "S5")):
        inside, rest = _prefix_topics(ts, ("long_ambiguous", "inferential"))
        d = dict(zip(ts.topics, ts.vector("S5", metric) - ts.vector("S4", metric)))
        gain_in, gain_rest = _mean([d[t] for t in inside]), _mean([d[t] for t in rest])
        out["s5_long_inferential"] = {"metric": metric, "topics": inside, "mean_diff_lnl_inf": gain_in,
                                      "mean_diff_other_topics": gain_rest, "held": gain_in > gain_rest}
    else:
        out["s5_long_inferential"] = {"held": None, "reason": "S4 or S5 not scored"}

    # inf05: every main model's INF05 AP inside INF05's random range
    t = config.INF05_TOPIC
    present = [m for m in config.MAIN_MODELS if ts.has(m)]
    if t in ts.topics and t in random and present:
        lo, hi = random[t]["AP_low"], random[t]["AP_high"]
        scores = {m: ts.cells.get((m, metric, t)) for m in present}
        inside = {m: lo <= s <= hi for m, s in scores.items()}
        out["inf05"] = {"metric": metric, "random_AP_low": lo, "random_AP_high": hi, "AP": scores,
                        "near_random": inside,
                        "held": all(inside.values()) if len(present) == len(config.MAIN_MODELS) else None}
    else:
        out["inf05"] = {"held": None, "reason": "INF05 or main models not scored"}
    return out


# ---------------------------------------------------------------- the step


def run_stats(query_rows, random, metrics_dir=None, stats_dir=None):
    """Write summary.csv, breakdowns.csv (results/metrics) and comparisons.csv, pairwise_grid.csv,
    breakdown_diffs.csv, predictions.json (results/stats). Returns the TopicScores and the tables."""
    from eval.scoring import write_rows
    ts = TopicScores(query_rows)
    idx = resamples(len(ts.topics))
    metrics_dir = Path(metrics_dir or config.REPORTS_DIR / "metrics")
    stats_dir = Path(stats_dir or config.REPORTS_DIR / "stats")
    tables = {"summary": summary(ts, idx), "breakdowns": breakdowns(ts, idx), "comparisons": comparisons(ts, idx),
              "pairwise_grid": pairwise_grid(ts, idx), "breakdown_diffs": breakdown_diffs(ts, idx),
              "predictions": predictions(ts, random)}
    write_rows(metrics_dir / "summary.csv", tables["summary"],
               ["model", "metric", "mean", "ci_low", "ci_high", "n_topics"])
    write_rows(metrics_dir / "breakdowns.csv", tables["breakdowns"],
               ["dimension", "level", "model", "metric", "mean", "ci_low", "ci_high", "n_topics"])
    write_rows(stats_dir / "comparisons.csv", tables["comparisons"],
               ["id", "model_a", "model_b", "metric", "mean_diff", "ci_low", "ci_high", "p_raw", "p_holm",
                "significant", "wins", "ties", "losses"])
    write_rows(stats_dir / "pairwise_grid.csv", tables["pairwise_grid"],
               ["model_a", "model_b", "metric", "mean_diff", "ci_low", "ci_high"])
    write_rows(stats_dir / "breakdown_diffs.csv", tables["breakdown_diffs"],
               ["id", "dimension", "level", "mean_diff", "ci_low", "ci_high", "n_topics"])
    stats_dir.mkdir(parents=True, exist_ok=True)
    (stats_dir / "predictions.json").write_text(json.dumps(tables["predictions"], indent=1), encoding="utf-8")
    return ts, tables
