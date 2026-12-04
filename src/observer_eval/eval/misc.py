"""Length check (masterplan 3.1), error analysis (5.5) and the labeling cost (4.5)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from observer_eval.eval.condensed import condense


def length_check(runs: dict, queries, passage_counts: dict, labels: dict):
    """Per model: mean over topics of the per-query Spearman correlation between a visit's passage count and its
    rank (1 = top; negative = longer visits rank higher), and the correlation between passage count and the
    number of topics a visit is relevant to."""
    qtopic = {q.query_id: q.topic_id for q in queries}
    rows = []
    for model, run in runs.items():
        per_topic = {}
        for qid, ranked in run.items():
            order = [v for v, _ in ranked]
            counts = [passage_counts.get(v, 0) for v in order]
            if len(set(counts)) < 2:
                continue
            rho = spearmanr(counts, range(1, len(order) + 1)).correlation
            if rho == rho:
                per_topic.setdefault(qtopic.get(qid), []).append(rho)
        vals = [np.mean(v) for v in per_topic.values()]
        rows.append({"model": model, "spearman_passages_vs_rank": float(np.mean(vals)) if vals else float("nan"),
                     "n_topics": len(vals)})
    clin = {q.topic_id: q.query_id for q in queries if q.wording == "clinical"}
    n_rel = {}
    for t, qid in clin.items():
        for v, lab in labels.get(qid, {}).items():
            n_rel[v] = n_rel.get(v, 0) + (lab == 1)
    vs = sorted(set(n_rel) & set(passage_counts))
    rel_rho = spearmanr([passage_counts[v] for v in vs], [n_rel[v] for v in vs]).correlation if len(vs) > 2 else float("nan")
    return rows, {"spearman_passages_vs_topics_relevant": float(rel_rho), "n_visits": len(vs)}


def missed_visits(runs: dict, queries, labels: dict):
    """Relevant visits a model ranks below R (condensed), with how many of the topic's wordings miss them."""
    meta = {q.query_id: q for q in queries}
    acc = {}
    for model, run in runs.items():
        for qid, ranked in run.items():
            q = meta.get(qid)
            if q is None:
                continue
            visits, rel, R = condense([v for v, _ in ranked], labels.get(qid, {}))
            if R == 0:
                continue
            for pos, v in enumerate(visits, 1):
                if rel[v] == 1 and pos > R:
                    key = (model, q.topic_id, v)
                    acc[key] = acc.get(key, 0) + 1
    rows = [{"model": m, "topic_id": t, "visit_id": v, "n_wordings_below_R": n} for (m, t, v), n in acc.items()]
    return sorted(rows, key=lambda r: (-r["n_wordings_below_R"], r["model"], r["topic_id"], r["visit_id"]))


def near_random(per_topic: pd.DataFrame, ranges: dict, means: dict, metric="AP"):
    rows = []
    for _, r in per_topic.iterrows():
        lo, hi = ranges.get(r["topic_id"], {}).get(metric, (np.nan, np.nan))
        rows.append({"model": r["model"], "topic_id": r["topic_id"], metric: r[metric],
                     "random_mean": means.get(r["topic_id"], {}).get(metric, np.nan), "random_low": lo,
                     "random_high": hi, "near_random": bool(lo <= r[metric] <= hi)})
    return sorted(rows, key=lambda r: (not r["near_random"], r[metric]))


def disagreement(per_topic: pd.DataFrame, models, metric="AP"):
    piv = per_topic.pivot_table(index="topic_id", columns="model", values=metric)
    piv = piv[[m for m in models if m in piv]]
    rows = []
    for t, row in piv.iterrows():
        row = row.dropna()
        if row.empty:
            continue
        rows.append({"topic_id": t, f"{metric}_min": float(row.min()), f"{metric}_max": float(row.max()),
                     "spread": float(row.max() - row.min()), "best_model": row.idxmax(), "worst_model": row.idxmin()})
    return sorted(rows, key=lambda r: -r["spread"])


def labeling_cost(cfg) -> dict:
    lab = cfg.labeling

    def load(p):
        p = Path(p)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    main, rep = load(cfg.paths.usage), load(cfg.paths.usage_repeat)
    if main is None:
        return {"available": False, "note": "llm_label_usage.json not found"}

    def tot(d):
        vals = list(d.values()) if isinstance(d, dict) else list(d)
        i = sum(int(v.get("input_tokens") or 0) for v in vals)
        o = sum(int(v.get("output_tokens") or 0) for v in vals)
        missing = sum(1 for v in vals if v.get("input_tokens") is None or v.get("output_tokens") is None)
        return len(vals), i, o, missing, [int(v.get("input_tokens") or 0) for v in vals]
    n, i, o, miss, inputs = tot(main)
    rn, ri, ro, rmiss, _ = tot(rep) if rep else (0, 0, 0, 0, [])
    pi, po = float(lab.price_input_usd_per_million), float(lab.price_output_usd_per_million)
    cost = (i + ri) / 1e6 * pi + (o + ro) / 1e6 * po
    return {"available": True, "n_calls": n, "input_tokens": i, "output_tokens": o, "repeat_calls": rn,
            "repeat_input_tokens": ri, "repeat_output_tokens": ro, "calls_missing_token_counts": miss + rmiss,
            "largest_call_input_tokens": max(inputs) if inputs else None,
            "median_call_input_tokens": float(np.median(inputs)) if inputs else None,
            "context_limit": int(lab.context_limit), "price_input_usd_per_million": pi,
            "price_output_usd_per_million": po, "estimated_cost_usd": round(cost, 2), "price_source": lab.price_source}
