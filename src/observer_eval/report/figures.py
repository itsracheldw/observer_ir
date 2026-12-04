"""Figures (masterplan 5.1-5.2): the same colour per model everywhere, the random baseline on every chart,
intervals on every estimate, the footnotes the masterplan asks for. Each figure is saved as .png (slides) and
.svg (report), with the CSV it was drawn from beside it."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FOOT_A = "95% topic-level bootstrap intervals; breakdowns are exploratory"
FOOT_B = "Secondary analysis on the same data as Report A; not independent evidence"


def _save(fig, out: Path, name: str, data: pd.DataFrame | None, foot: str, fake: bool):
    out.mkdir(parents=True, exist_ok=True)
    note = foot + ("   [FIXTURE RUN WITH FAKE MODELS: NOT RESULTS]" if fake else "")
    fig.text(0.01, 0.01, note, fontsize=7, color="#555555", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=200 if ext == "png" else None)
    plt.close(fig)
    if data is not None:
        data.to_csv(out / f"{name}.csv", index=False)
    return [str(out / f"{name}.png")]


def overall(summary: pd.DataFrame, per_topic: pd.DataFrame, models, colors, metric, out, fake, n_topics):
    s = summary[(summary.metric == metric)].set_index("model")
    ms = [m for m in models if m in s.index]
    fig, ax = plt.subplots(figsize=(7, 4))
    rng = np.random.default_rng(5980)
    for i, m in enumerate(ms):
        pts = per_topic[per_topic.model == m][metric].to_numpy()
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(pts)), pts, s=8, alpha=0.35, color=colors.get(m, "#333"))
        r = s.loc[m]
        ax.errorbar(i, r["mean"], yerr=[[r["mean"] - r["ci_low"]], [r["ci_high"] - r["mean"]]], fmt="o",
                    color=colors.get(m, "#333"), markersize=8, capsize=5, lw=2)
    if "random" in s.index:
        ax.axhline(s.loc["random", "mean"], ls="--", color=colors.get("random", "#888"),
                   label=f"random order ({s.loc['random', 'mean']:.2f})")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_xticks(range(len(ms)), ms)
    ax.set_ylim(0, 1)
    ax.set_ylabel(f"mean {metric} over {n_topics} topics (95% CI); dots = topics")
    ax.set_title(f"Overall {metric}")
    return _save(fig, out, f"overall_{metric.replace('@', '_at_')}", s.reset_index(), FOOT_A, fake)


def breakdown(rows: pd.DataFrame, dim: str, models, colors, metric, out, fake, random_rows=None):
    sub = rows[(rows.dimension == dim) & (rows.metric == metric)]
    if sub.empty:
        return []
    levels = list(dict.fromkeys(sub["level"]))
    if dim == "wording":
        order = ["clinical", "lay", "long_sentence", "shorthand", "misspelling"]
        levels = [l for l in order if l in levels] + [l for l in levels if l not in order]
    ms = [m for m in models if m in set(sub.model)]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(levels) + 2.2))
    width = 0.8 / max(1, len(ms))
    for j, m in enumerate(ms):
        for i, lv in enumerate(levels):
            r = sub[(sub.model == m) & (sub.level == lv)]
            if r.empty:
                continue
            r = r.iloc[0]
            y = i + (j - (len(ms) - 1) / 2) * width
            ax.errorbar(r["mean"], y, xerr=[[r["mean"] - r["ci_low"]], [r["ci_high"] - r["mean"]]], fmt="o",
                        color=colors.get(m, "#333"), markersize=4, capsize=2, lw=1,
                        label=m if i == 0 else None)
    if random_rows is not None:
        rr = random_rows[(random_rows.dimension == dim) & (random_rows.metric == metric)]
        for i, lv in enumerate(levels):
            v = rr[rr.level == lv]
            if not v.empty:
                ax.plot([v.iloc[0]["mean"]] * 2, [i - 0.45, i + 0.45], color=colors.get("random", "#888"), ls=":",
                        label="random" if i == 0 else None)
    n = sorted(set(sub["n_topics"]))
    ax.set_yticks(range(len(levels)), levels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"mean {metric} (95% CI), {'/'.join(map(str, n))} topics per row")
    ax.legend(frameon=False, fontsize=7, ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.12 - 0.6 / len(levels)))
    ax.set_title(f"{metric} by {dim.replace('_', ' ')}")
    return _save(fig, out, f"by_{dim}", sub, FOOT_A, fake)


def wording_drop(drops: pd.DataFrame, models, colors, out, fake):
    if drops.empty:
        return []
    ws = list(dict.fromkeys(drops["wording"]))
    ms = [m for m in models if m in set(drops.model)]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    width = 0.8 / max(1, len(ms))
    for j, m in enumerate(ms):
        for i, w in enumerate(ws):
            r = drops[(drops.model == m) & (drops.wording == w)]
            if r.empty:
                continue
            r = r.iloc[0]
            x = i + (j - (len(ms) - 1) / 2) * width
            ax.errorbar(x, r["change_from_clinical"], yerr=[[r["change_from_clinical"] - r["ci_low"]],
                                                              [r["ci_high"] - r["change_from_clinical"]]],
                        fmt="o", color=colors.get(m, "#333"), markersize=4, capsize=2, label=m if i == 0 else None)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xticks(range(len(ws)), ws)
    ax.set_ylabel("change in AP from clinical wording (95% CI)")
    ax.legend(frameon=False, fontsize=7, ncol=6)
    ax.set_title("Each model's change from clinical wording, paired by topic")
    return _save(fig, out, "wording_drop", drops, FOOT_A, fake)


def rank_probs(rank_df: pd.DataFrame, colors, out, fake):
    if rank_df.empty:
        return []
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar(rank_df["model"], rank_df["p_first"], color=[colors.get(m, "#333") for m in rank_df["model"]])
    for i, r in rank_df.reset_index(drop=True).iterrows():
        ax.text(i, r["p_first"] + 0.02, f"rank {r['rank_ci_low']:.0f}-{r['rank_ci_high']:.0f}", ha="center", fontsize=7)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("P(ranked first on mean AP)")
    ax.set_title("Which system leads (topic resamples)")
    return _save(fig, out, "rank_probs", rank_df, FOOT_B, fake)


def quality_vs_cost(summary: pd.DataFrame, timing: pd.DataFrame, colors, out, fake):
    s = summary[summary.metric == "AP"].set_index("model")
    t = timing.set_index("model")
    ms = [m for m in t.index if m in s.index and pd.notna(t.loc[m, "median_ms"])]
    if not ms:
        return []
    fig, ax = plt.subplots(figsize=(6.5, 4))
    rows = []
    for m in ms:
        x, r = max(t.loc[m, "median_ms"], 1e-3), s.loc[m]
        ax.errorbar(x, r["mean"], yerr=[[r["mean"] - r["ci_low"]], [r["ci_high"] - r["mean"]]], fmt="o",
                    color=colors.get(m, "#333"), capsize=3)
        setup = t.loc[m, "setup_seconds"]
        ax.annotate(f"{m} (setup {setup / 60:.1f} min)", (x, r["mean"]), textcoords="offset points",
                    xytext=(6, 4), fontsize=7)
        rows.append({"model": m, "AP": r["mean"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                     "median_ms": x, "setup_seconds": setup, "device": t.loc[m, "device"]})
    if "random" in s.index:
        ax.axhline(s.loc["random", "mean"], ls="--", color=colors.get("random", "#888"), label="random order")
        ax.legend(frameon=False, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("median time per query (ms, log scale)")
    ax.set_ylabel("mean AP (95% CI)")
    ax.set_title("Quality vs time per query")
    return _save(fig, out, "quality_vs_cost", pd.DataFrame(rows), FOOT_B, fake)
