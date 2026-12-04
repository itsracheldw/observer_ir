"""Cost, error analysis, ranking, headline and figures (protocol 4.5, 5; docs/OUTPUTS.md sections 7, 8, 9, 10).

Numbers and IDs only: the error lists name topics and visit IDs, never text.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.metrics import condense
from eval.scoring import write_rows
from eval.stats import resamples
from pipeline import config

MODEL_COLORS = {"S1": "#4C72B0", "S2": "#DD8452", "S3": "#55A868", "S4": "#C44E52", "S5": "#8172B3",
                "random": "#8C8C8C"}


# ---------------------------------------------------------------- labeling cost (protocol 4.5)


def labeling_cost(main_path=None, repeat_path=None):
    """labeling_cost.json fields from the notebook's usage logs ({visit: {prompt_tokens, completion_tokens}}), priced
    in DBUs x USD per DBU (config). None if the main log is missing."""
    main_path = Path(main_path or config.LABEL_USAGE_JSON)
    repeat_path = Path(repeat_path or config.LABEL_USAGE_REPEAT_JSON)
    if not main_path.exists():
        return None
    logs = [json.loads(main_path.read_text(encoding="utf-8"))]
    if repeat_path.exists():
        logs.append(json.loads(repeat_path.read_text(encoding="utf-8")))
    calls = [u for log in logs for u in log.values()]
    tin = sum(u.get("prompt_tokens") or 0 for u in calls)
    tout = sum(u.get("completion_tokens") or 0 for u in calls)
    usd_in = config.LABELING_DBU_PER_MTOK_INPUT * config.LABELING_USD_PER_DBU
    usd_out = config.LABELING_DBU_PER_MTOK_OUTPUT * config.LABELING_USD_PER_DBU
    return {"n_calls": len(calls), "input_tokens": tin, "output_tokens": tout,
            "repeat_run_calls": len(logs[1]) if len(logs) > 1 else 0,
            "calls_missing_token_counts": sum(1 for u in calls if u.get("prompt_tokens") is None),
            "price_per_million_input_usd": round(usd_in, 4), "price_per_million_output_usd": round(usd_out, 4),
            "estimated_cost_usd": round(tin / 1e6 * usd_in + tout / 1e6 * usd_out, 2),
            "price_source": config.LABELING_PRICE_SOURCE}


# ---------------------------------------------------------------- error analysis (OUTPUTS section 8)


def hard_topics(ts, random):
    """Every main model x topic, with the topic's random AP and range; near_random when AP lies inside it."""
    rows = []
    for m in config.MAIN_MODELS:
        if not ts.has(m):
            continue
        for t in ts.topics:
            if t not in random:
                continue
            ap = ts.cells[(m, config.PRIMARY_METRIC, t)]
            lo, hi = random[t]["AP_low"], random[t]["AP_high"]
            rows.append({"topic_id": t, "model": m, "AP": ap, "random_AP": random[t]["mean"]["AP"],
                         "random_AP_low": lo, "random_AP_high": hi, "near_random": lo <= ap <= hi})
    return sorted(rows, key=lambda r: (not r["near_random"], r["AP"]))


def disagreement(ts):
    """Topics sorted by the spread of AP across the main models."""
    present = [m for m in config.MAIN_MODELS if ts.has(m)]
    rows = []
    for t in ts.topics:
        aps = {m: ts.cells[(m, config.PRIMARY_METRIC, t)] for m in present}
        if not aps:
            continue
        best, worst = max(aps, key=aps.get), min(aps, key=aps.get)
        rows.append({"topic_id": t, "question_type": ts.info[t][0], "topic_area": ts.info[t][1],
                     "AP_min": aps[worst], "AP_max": aps[best], "AP_spread": aps[best] - aps[worst],
                     "best_model": best, "worst_model": worst})
    return sorted(rows, key=lambda r: -r["AP_spread"])


def missed_visits(runs, queries, labels, exclude=()):
    """Relevant visits that a main model leaves outside its top 10 in every wording of the topic; one row per
    (visit, topic) missed by at least one model, with how many models missed it. IDs only."""
    present = [m for m in config.MAIN_MODELS if m in runs]
    by_topic = defaultdict(list)
    for q in queries:
        if q.topic_id not in exclude:
            by_topic[q.topic_id].append(q.query_id)
    rows = []
    for t, qids in sorted(by_topic.items()):
        relevant = [v for v, g in labels[qids[0]].items() if g == 1]
        for v in relevant:
            missed = 0
            for m in present:
                orders = runs[m][0]
                tops = [condense(orders[q], labels[q])[0][:config.CUTOFF] for q in qids if q in orders]
                if tops and all(v not in top for top in tops):
                    missed += 1
            if missed:
                rows.append({"visit_id": v, "topic_id": t, "n_models_missed": missed})
    return sorted(rows, key=lambda r: (-r["n_models_missed"], r["topic_id"], r["visit_id"]))


# ---------------------------------------------------------------- ranking (protocol 4.5)


def rank_probabilities(ts, topics=None, metric=config.PRIMARY_METRIC, idx=None):
    """{model: (p_first, rank_low, rank_high)} over the topic resamples; exact ties share the better rank."""
    present = [m for m in config.MAIN_MODELS if ts.has(m)]
    if not present:
        return {}
    topics = topics or ts.topics
    M = np.vstack([ts.vector(m, metric, topics) for m in present])      # models x topics
    idx = resamples(len(topics)) if idx is None else idx
    means = M[:, idx].mean(axis=2)                                       # models x resamples
    ranks = 1 + (means[None, :, :] > means[:, None, :]).sum(axis=1)     # 1 + number of models strictly better
    return {m: (float(np.mean(ranks[i] == 1)), float(np.percentile(ranks[i], 2.5)),
                float(np.percentile(ranks[i], 97.5))) for i, m in enumerate(present)}


def ranking_tables(ts):
    probs = rank_probabilities(ts)
    rank_rows = [{"model": m, "p_first": p, "rank_ci_low": lo, "rank_ci_high": hi} for m, (p, lo, hi) in probs.items()]
    leaders = []
    for dimension in ("question_type", "topic_area"):
        for level, topics in sorted(ts.level_topics(dimension).items()):
            pr = rank_probabilities(ts, topics, idx=resamples(len(topics)))
            if pr:
                m = max(pr, key=lambda k: pr[k][0])
                leaders.append({"dimension": dimension, "level": level, "leading_model": m, "p_first": pr[m][0]})
    return rank_rows, leaders


# ---------------------------------------------------------------- headline (OUTPUTS section 7)


def read_timing(path=None):
    path = Path(path or config.REPORTS_DIR / "timing" / "timing.csv")
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as fh:
        return {r["model"]: r for r in csv.DictReader(fh)}


def headline(summary_rows, rank_rows, timing):
    """The numbers the talk quotes. Leaders = models whose 95% rank interval includes first place; the
    recommendation is the fastest leader per query (protocol 4.5)."""
    ap = {r["model"]: r for r in summary_rows if r["metric"] == config.PRIMARY_METRIC}
    leaders = [r["model"] for r in rank_rows if r["rank_ci_low"] <= 1]
    best = [{"model": m, "AP": ap[m]["mean"], "ci_low": ap[m]["ci_low"], "ci_high": ap[m]["ci_high"]}
            for m in leaders if m in ap]
    out = {"best_models": best, "baseline_S1_AP": ap.get("S1", {}).get("mean"),
           "random_AP": ap.get("random", {}).get("mean")}
    main_device = timing.get("S1", {}).get("device")
    timed = [m for m in leaders if m in timing and timing[m]["device"] == main_device]
    other = [m for m in leaders if m in timing and timing[m]["device"] != main_device]
    if other:
        out["leaders_timed_on_another_device"] = {m: timing[m]["device"] for m in other}
    if timed:
        rec = min(timed, key=lambda m: float(timing[m]["median_ms_per_query"]))
        out.update({"recommended_model": rec, "recommended_AP": ap.get(rec, {}).get("mean"),
                    "median_ms_per_query": float(timing[rec]["median_ms_per_query"]),
                    "setup_seconds": float(timing[rec]["setup_seconds"]),
                    "reason": ("the only model whose rank interval includes first place" if len(leaders) == 1 else
                               f"fastest per query on {main_device} of the models whose rank interval includes "
                               f"first place ({', '.join(leaders)})"
                               + (f"; {', '.join(other)} timed on another device, not compared (protocol 3.5)"
                                  if other else ""))})
    return out


# ---------------------------------------------------------------- figures (OUTPUTS section 10)


def _save(fig, out, name, rows, fields):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.svg", bbox_inches="tight")
    write_rows(out / f"{name}.csv", rows, fields)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return out / f"{name}.png"


def figures(summary_rows, breakdown_rows, timing, n_topics, out_dir=None, rank_rows=None):
    """overall_ap, by_question_type, by_wording, by_topic_area, quality_vs_cost (and rank_probs when given)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out_dir or config.REPORTS_DIR / "figures")
    metric = config.PRIMARY_METRIC
    ap = {r["model"]: r for r in summary_rows if r["metric"] == metric}
    models = [m for m in config.MAIN_MODELS if m in ap]
    written = []
    if not models:
        return written
    rand = ap.get("random", {}).get("mean")

    rows = [ap[m] for m in models] + ([ap["random"]] if "random" in ap else [])
    fig, ax = plt.subplots(figsize=(6, 4))
    means = [ap[m]["mean"] for m in models]
    err = [[ap[m]["mean"] - ap[m]["ci_low"] for m in models], [ap[m]["ci_high"] - ap[m]["mean"] for m in models]]
    ax.bar(models, means, yerr=err, capsize=4, color=[MODEL_COLORS[m] for m in models])
    if rand is not None:
        ax.axhline(rand, color=MODEL_COLORS["random"], linestyle="--", label=f"random ({rand:.2f})")
        ax.legend(frameon=False)
    ax.set_ylabel(f"mean {metric} (95% CI), n = {n_topics} topics")
    ax.set_ylim(0, 1)
    ax.set_title(f"Overall {metric}")
    written.append(_save(fig, out, "overall_ap", rows, ["model", "metric", "mean", "ci_low", "ci_high", "n_topics"]))

    for dimension, name in (("question_type", "by_question_type"), ("wording", "by_wording"),
                            ("topic_area", "by_topic_area")):
        sub = [r for r in breakdown_rows if r["dimension"] == dimension and r["metric"] == metric]
        levels = sorted({r["level"] for r in sub}, key=lambda x: (config.WORDINGS.index(x)
                                                                   if x in config.WORDINGS else 99, x))
        if not levels:
            continue
        cell = {(r["level"], r["model"]): r for r in sub}
        fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(levels)), 4))
        width = 0.8 / len(models)
        x = np.arange(len(levels))
        for i, m in enumerate(models):
            vals = [cell[(lv, m)]["mean"] if (lv, m) in cell else np.nan for lv in levels]
            ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=m, color=MODEL_COLORS[m])
        rvals = [cell[(lv, "random")]["mean"] if (lv, "random") in cell else np.nan for lv in levels]
        ax.scatter(x, rvals, marker="_", s=600, color=MODEL_COLORS["random"], label="random", zorder=3)
        n = sorted({r["n_topics"] for r in sub})
        ax.set_xticks(x, levels, rotation=30, ha="right")
        ax.set_ylabel(f"mean {metric}, n = {'/'.join(map(str, n))} topics per bar")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, ncol=3, fontsize=8)
        ax.set_title(f"{metric} by {dimension.replace('_', ' ')}")
        written.append(_save(fig, out, name, sub,
                             ["dimension", "level", "model", "metric", "mean", "ci_low", "ci_high", "n_topics"]))

    timed = [m for m in models if m in timing]
    if timed:
        rows = [{"model": m, "AP": ap[m]["mean"], "ci_low": ap[m]["ci_low"], "ci_high": ap[m]["ci_high"],
                 "median_ms_per_query": float(timing[m]["median_ms_per_query"]), "device": timing[m]["device"]}
                for m in timed]
        fig, ax = plt.subplots(figsize=(6, 4))
        main_device = rows[0]["device"] if rows[0]["model"] == "S1" else timing.get("S1", {}).get("device")
        for r in rows:
            same = r["device"] == main_device
            ax.errorbar(r["median_ms_per_query"], r["AP"], yerr=[[r["AP"] - r["ci_low"]], [r["ci_high"] - r["AP"]]],
                        fmt="o" if same else "s", mfc=MODEL_COLORS[r["model"]] if same else "white",
                        color=MODEL_COLORS[r["model"]], capsize=3)
            label = r["model"] if same else f"{r['model']} ({r['device']}, not comparable)"
            ax.annotate(label, (r["median_ms_per_query"], r["AP"]), textcoords="offset points", xytext=(6, 4),
                        fontsize=8 if not same else 10)
        if rand is not None:
            ax.axhline(rand, color=MODEL_COLORS["random"], linestyle="--", label="random")
            ax.legend(frameon=False)
        ax.set_xscale("log")
        ax.set_xlabel(f"median time per query (ms, log scale; {main_device} unless marked)")
        ax.set_ylabel(f"mean {metric} (95% CI), n = {n_topics} topics")
        ax.set_title("Quality vs time per query")
        written.append(_save(fig, out, "quality_vs_cost", rows,
                             ["model", "AP", "ci_low", "ci_high", "median_ms_per_query", "device"]))

    if rank_rows:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar([r["model"] for r in rank_rows], [r["p_first"] for r in rank_rows],
               color=[MODEL_COLORS.get(r["model"], "#333333") for r in rank_rows])
        ax.set_ylabel(f"P(ranked first on {metric}), {config.BOOTSTRAP_RESAMPLES:,} topic resamples")
        ax.set_ylim(0, 1)
        ax.set_title("Which system leads")
        written.append(_save(fig, out, "rank_probs", rank_rows, ["model", "p_first", "rank_ci_low", "rank_ci_high"]))
    return written
