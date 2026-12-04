"""Scores (protocol 4.1, 4.2; docs/OUTPUTS.md section 4): every metric for every model x query, from the run files.

- Unsure visits are removed from each ranking first (condensed lists, eval/metrics.condense).
- Topics whose labels have no relevant visit are excluded (protocol 2.4) and listed.
- The random baseline is the mean of each metric over 1,000 random orders of the condensed visit list (seed 5980);
  the random range is the 2.5th-97.5th percentile of AP over the same shuffles (protocol 4.1). The 5 wordings of a
  topic share labels, so the baseline is drawn once per topic and written for each of its queries.
- The hand-written metrics are checked against ir-measures on every model x query (protocol 3.5).

Reads run files and labels; writes IDs and numbers only.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.metrics import condense, score_query
from pipeline import config
from pipeline.ranking import has_tie_in_top, read_run

# ir-measures names for config.METRICS
IR_MEASURES = {"AP": "AP", "nDCG@10": "nDCG@10", "R-prec": "Rprec", "P@10": "P@10", "R@10": "R@10",
               "R@50": "R@50", "RR": "RR"}
QUERY_FIELDS = ("model", "query_id", "topic_id", "wording", "question_type", "topic_area")


# ---------------------------------------------------------------- inputs


def load_labels(path=None):
    """{query_id: {visit: 1, 0 or -1}} from the label file (columns visit_1 ... visit_104)."""
    with open(path or config.LABELS_CSV, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {r["query_id"]: {int(c.split("_", 1)[1]): int(r[c]) for c in r if c and c.startswith("visit_")}
            for r in rows}


def load_runs(models, runs_dir=None, prefix=""):
    """{model: (orders, scores)} for each model whose run file exists; missing models are skipped."""
    out = {}
    for m in models:
        path = Path(runs_dir or config.RUNS_DIR) / f"{prefix}{m}.run"
        if path.exists():
            out[m] = read_run(path)
    return out


def excluded_topics(queries, labels):
    """Topics whose labels have no relevant visit (protocol 2.4)."""
    by_topic = defaultdict(list)
    for q in queries:
        by_topic[q.topic_id].append(q.query_id)
    return sorted(t for t, qids in by_topic.items()
                  if not any(g == 1 for qid in qids for g in labels.get(qid, {}).values()))


# ---------------------------------------------------------------- random baseline


def random_baseline(queries, labels, shuffles=config.RANDOM_BASELINE_SHUFFLES, seed=config.SEED, exclude=()):
    """{topic: {"mean": {metric: value}, "AP_low": x, "AP_high": y}}: each metric under random orders of the topic's
    condensed visit list. One generator, topics in sorted order, so the numbers are reproducible."""
    rng = np.random.default_rng(seed)
    first = {}
    for q in queries:
        first.setdefault(q.topic_id, q.query_id)
    out = {}
    for topic in sorted(first):
        if topic in exclude:
            continue
        lab = labels[first[topic]]
        visits, expected = condense(sorted(lab), lab)
        visits = np.array(visits)
        runs = [score_query(list(rng.permutation(visits)), expected) for _ in range(shuffles)]
        ap = np.array([r["AP"] for r in runs])
        out[topic] = {"mean": {m: float(np.mean([r[m] for r in runs])) for m in config.METRICS},
                      "AP_low": float(np.percentile(ap, 2.5)), "AP_high": float(np.percentile(ap, 97.5))}
    return out


# ---------------------------------------------------------------- per query and per topic


def per_query(runs, queries, labels, random=None, exclude=()):
    """One dict per model x query: the QUERY_FIELDS, every metric and tie_in_top10 (the full ranking, before
    condensing); plus a `random` row per query when `random` is given."""
    rows = []
    for model, (orders, scores) in runs.items():
        for q in queries:
            if q.topic_id in exclude or q.query_id not in orders:
                continue
            ranked, expected = condense(orders[q.query_id], labels[q.query_id])
            row = dict(zip(QUERY_FIELDS, (model, q.query_id, q.topic_id, q.wording, q.category, q.topic_area)))
            row.update(score_query(ranked, expected))
            row["tie_in_top10"] = has_tie_in_top(orders[q.query_id], scores[q.query_id], config.CUTOFF)
            rows.append(row)
    if random:
        for q in queries:
            if q.topic_id in random:
                row = dict(zip(QUERY_FIELDS, ("random", q.query_id, q.topic_id, q.wording, q.category, q.topic_area)))
                row.update(random[q.topic_id]["mean"])
                row["tie_in_top10"] = ""
                rows.append(row)
    return rows


def per_topic(query_rows, random=None):
    """The 5 wordings averaged into one row per model x topic, with the topic's random AP range."""
    groups = defaultdict(list)
    for r in query_rows:
        groups[(r["model"], r["topic_id"])].append(r)
    out = []
    for (model, topic), rows in groups.items():
        row = {"model": model, "topic_id": topic, "question_type": rows[0]["question_type"],
               "topic_area": rows[0]["topic_area"]}
        row.update({m: float(np.mean([r[m] for r in rows])) for m in config.METRICS})
        row["n_wordings"] = len(rows)
        if random and topic in random:
            row["random_AP_low"], row["random_AP_high"] = random[topic]["AP_low"], random[topic]["AP_high"]
        out.append(row)
    return out


# ---------------------------------------------------------------- ir-measures cross-check


def ir_measures_check(runs, labels, query_ids=None):
    """Largest absolute difference per metric between eval/metrics.py and ir-measures over every model x query, on
    the condensed lists. The run is passed with score = -rank, so ir-measures keeps the shared tie order."""
    import ir_measures
    measures = {m: ir_measures.parse_measure(IR_MEASURES[m]) for m in config.METRICS}
    worst = {m: 0.0 for m in config.METRICS}
    n = 0
    for model, (orders, _) in runs.items():
        qrels, run, ours = [], [], {}
        for qid, order in orders.items():
            if query_ids is not None and qid not in query_ids:
                continue
            ranked, expected = condense(order, labels[qid])
            if not expected:
                continue
            ours[qid] = score_query(ranked, expected)
            qrels += [ir_measures.Qrel(qid, str(v), 1 if g == 1 else 0) for v, g in labels[qid].items() if g != -1]
            run += [ir_measures.ScoredDoc(qid, str(v), -float(r)) for r, v in enumerate(ranked, 1)]
        for res in ir_measures.iter_calc(list(measures.values()), qrels, run):
            name = next(m for m, meas in measures.items() if meas == res.measure)
            worst[name] = max(worst[name], abs(res.value - ours[res.query_id][name]))
        n += len(ours)
    return {"n_model_queries": n, "max_abs_diff": worst,
            "agree": all(d < 1e-9 for d in worst.values())}


# ---------------------------------------------------------------- writing


def write_rows(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    return path


def score_all(models, queries, labels, runs_dir=None, out_dir=None, prefix="", random=None):
    """Score every model's run files and write per_query.csv and per_topic.csv into `out_dir` (default
    results/metrics). Returns (query rows, topic rows, random baseline, excluded topics, runs)."""
    exclude = excluded_topics(queries, labels)
    runs = load_runs(models, runs_dir, prefix)
    if random is None:
        random = random_baseline(queries, labels, exclude=exclude)
    q_rows = per_query(runs, queries, labels, random, exclude)
    t_rows = per_topic(q_rows, random)
    out = Path(out_dir or config.REPORTS_DIR / "metrics")
    write_rows(out / "per_query.csv", q_rows, [*QUERY_FIELDS, *config.METRICS, "tie_in_top10"])
    write_rows(out / "per_topic.csv", t_rows, ["model", "topic_id", "question_type", "topic_area",
                                               *config.METRICS, "random_AP_low", "random_AP_high"])
    return q_rows, t_rows, random, exclude, runs
