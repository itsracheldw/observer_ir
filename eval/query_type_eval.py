"""How well does each system do on each TYPE of question? Retrieval systems, and optionally the full agent with a
language model, scored on the category query set with 95% confidence intervals.

    python eval/query_type_eval.py                                   # retrieval systems, held-out test questions
    python eval/query_type_eval.py --llm none ollama:qwen2.5:7b      # + the agent without and with Qwen
    python eval/query_type_eval.py --systems bm25 observer_ltr observer_ltr_ce
    python eval/query_type_eval.py --split dev                       # dev (the learned re-ranker was fitted on dev)
    python eval/query_type_eval.py --key silver                      # earlier reviewed silver standard (reference)

The category query set (data/category_queries.csv, labels in data/golden_category.jsonl) has 200 queries:
8 categories x 5 topic areas x 5 wordings. Each topic is one information need asked five ways, so the report breaks
scores down three ways:

- by category: plain condition or finding, negation, abbreviations and shorthand, temporal status, rare or specific
  terminology, medication or procedure, long or ambiguous natural language, inferential (reasoning within a record);
- by wording: clinical, lay, long sentence, shorthand, misspelling (the same needs, phrased differently);
- by topic area: symptoms and findings, medications and treatment, preventive care and screening, lifestyle and
  health behaviors, communication and visit experience.

Test by default (16 topics, 80 queries, 10 per category): the learned re-ranker is fitted and tuned on dev with
topic-grouped cross-validation, so dev scores of observer_ltr are in-sample; --split dev says so in the report. Each
cell is mean nDCG@10 with a 95% bootstrap interval over the questions (2,000 resamples, seed 5980): with about 10
questions per cell, read overlapping intervals as "no clear difference".

--llm runs one fresh conversation per question through the agent (none = the rule agent; ollama:..., databricks:...,
claude:... = the tool agent with that model; remote models need OBSERVER_ALLOW_REMOTE_LLM=1) and scores the visits it
returns (ranked_ids). Writes results/<time>_query_types.md (numbers only) and, if matplotlib is installed, a chart
results/<time>_query_types.png. Earlier answer keys have their own category names; they are grouped as they come.
"""
import argparse
import random
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from core.data import GOLDEN, fingerprint, load_jsonl, load_visits  # noqa: E402
from core.retrieval import SYSTEMS, Searcher  # noqa: E402
from metrics import aggregate, score_example  # noqa: E402

CATEGORIES = ["Plain condition or finding", "Negation", "Abbreviations and shorthand", "Temporal status",
              "Rare or specific terminology", "Medication or procedure", "Long or ambiguous natural language",
              "Inferential (reasoning within a record)"]
WORDINGS = ["clinical", "lay", "long_sentence", "shorthand", "misspelling"]
TOPIC_AREAS = ["Symptoms and findings", "Medications and treatment", "Preventive care and screening",
               "Lifestyle and health behaviors", "Communication and visit experience"]
DEFAULT_SYSTEMS = ["bm25", "observer_sparse", "observer_ltr"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # validated categorical slots 1-4 (dataviz default palette)


def ordered(values, order):
    """The groups present, in the set's fixed order first, then any others (earlier keys) alphabetically."""
    present = set(values)
    return [v for v in order if v in present] + sorted(present - set(order))


def bootstrap(values, n=2000, seed=5980):
    """(mean, low, high): 95% percentile interval of the mean over resampled questions."""
    if not values:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n))
    return sum(values) / len(values), means[int(0.025 * n)], means[int(0.975 * n) - 1]


def load_examples(key, split):
    if key == "silver":
        rows = load_jsonl(ROOT / "data" / "silver_standard.jsonl")
        return [e for e in rows if e["expected_output"]]
    rows = [e for e in load_jsonl(GOLDEN) if e["expected_output"]]
    keep = {"all": ("train", "dev", "test")}.get(split, (split,))
    return [e for e in rows if e.get("split") in keep]


def score_systems(names, visits, examples):
    """{system: [per-question score dict]} for every system that loads; skipped ones are reported."""
    out, skipped = {}, {}
    for name in names:
        try:
            s = Searcher(visits, SYSTEMS[name])
        except Exception as e:  # noqa: BLE001 - a model that can't download, or a re-ranker for other data
            skipped[name] = f"{type(e).__name__}: {str(e)[:120]}"
            print(f"  skipping {name}: {skipped[name]}")
            continue
        out[name] = [score_example([r["doc_id"] for r in s.search(e["input"], k=20)], e["expected_output"])
                     for e in examples]
        print(f"  {name}: nDCG@10 {aggregate(out[name])['nDCG@10']:.3f}", flush=True)
    return out, skipped


def score_agents(specs, visits, examples, system):
    """{"agent (<model>)": [per-question score]} from one fresh conversation per question."""
    from core.lc_agent import make_agent
    vmap = {v["doc_id"]: v for v in visits}
    searcher = Searcher(visits, SYSTEMS[system])
    out, notes = {}, {}
    for spec in specs:
        agent = make_agent(searcher, vmap, spec)
        name = "agent, no model" if spec in (None, "", "none") else f"agent, {spec}"
        if spec not in (None, "", "none") and not getattr(agent, "use_model", False):
            notes[name] = f"model unavailable ({getattr(agent, 'llm_status', 'rule agent used')}); rule agent scored"
        scores, fallbacks = [], 0
        for i, e in enumerate(examples, 1):
            res = agent.turn(agent.new_session(), e["input"])
            fallbacks += bool(res.get("fallback"))
            scores.append(score_example(res["ranked_ids"], e["expected_output"]))
            print(f"   {name} {i}/{len(examples)} {res['timings']['total_ms'] / 1000:.1f} s", flush=True)
        out[name] = scores
        notes.setdefault(name, f"{fallbacks}/{len(examples)} turns used a fallback")
    return out, notes


def group_table(results, examples, field, order, title):
    """(groups, cells, markdown lines): mean nDCG@10 with its 95% interval per group of questions."""
    names = list(results)
    groups = ordered([e.get(field) for e in examples if e.get(field)], order)
    lines = [f"| {title} (questions) | " + " | ".join(names) + " | best |", "|---" * (len(names) + 2) + "|"]
    cells = {}
    for g in groups:
        idx = [i for i, e in enumerate(examples) if e.get(field) == g]
        row = []
        for n in names:
            m, lo, hi = bootstrap([results[n][i]["nDCG@10"] for i in idx])
            cells[(g, n)] = (m, lo, hi)
            row.append(f"{m:.3f} ({lo:.2f}-{hi:.2f})")
        top = max(cells[(g, n)][0] for n in names)
        leaders = [n for n in names if cells[(g, n)][0] >= top - 1e-9]
        lines.append(f"| {g} ({len(idx)}) | " + " | ".join(row) + f" | {leaders[0] if len(leaders) == 1 else 'tie'} |")
    return groups, cells, lines


def tables(results, examples):
    """Category table (with the overall row), recall / MRR by category, and the wording and topic-area tables."""
    names = list(results)
    cats, cells, main = group_table(results, examples, "category", CATEGORIES, "Category")
    overall = [bootstrap([r["nDCG@10"] for r in results[n]]) for n in names]
    main.append(f"| **all ({len(examples)})** | " + " | ".join(f"**{m:.3f}** ({lo:.2f}-{hi:.2f})" for m, lo, hi in overall)
                + f" | {names[max(range(len(names)), key=lambda k: overall[k][0])]} |")
    recall = ["| Category | " + " | ".join(f"{n} R@10 / MRR" for n in names) + " |", "|---" * (len(names) + 1) + "|"]
    for c in cats:
        idx = [i for i, e in enumerate(examples) if e.get("category") == c]
        recall.append(f"| {c} | " + " | ".join(
            "{:.3f} / {:.3f}".format(*(sum(results[n][i][k] for i in idx) / len(idx) for k in ("Recall@10", "MRR")))
            for n in names) + " |")
    wording = group_table(results, examples, "wording", WORDINGS, "Wording")[2]
    areas = group_table(results, examples, "topic_area", TOPIC_AREAS, "Topic area")[2]
    return cats, cells, main, recall, wording, areas


def chart(path, fams, names, cells):
    """Horizontal grouped bars: one group per query category, one bar per system, with its 95% interval and value."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    names = names[:4]  # four validated colours; more systems -> see the table
    h = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(9, 1.6 + 0.28 * len(fams) * len(names)))
    for k, n in enumerate(names):
        # first system at the top of each group, so bars read in legend order; first category at the top
        ys = [(len(fams) - 1 - i) - (k - (len(names) - 1) / 2) * h for i in range(len(fams))]
        ms = [cells[(f, n)][0] for f in fams]
        err = [[m - cells[(f, n)][1] for f, m in zip(fams, ms)], [cells[(f, n)][2] - m for f, m in zip(fams, ms)]]
        ax.barh(ys, ms, height=h * 0.86, color=COLORS[k], label=n, edgecolor="white", linewidth=1)
        ax.errorbar(ms, ys, xerr=err, fmt="none", ecolor="#666666", elinewidth=1, capsize=2)
        for y, m, f in zip(ys, ms, fams):
            ax.text(min(cells[(f, n)][2] + 0.012, 0.96), y, f"{m:.2f}", va="center", fontsize=8, color="#191919")
    ax.set_yticks(range(len(fams)))
    ax.set_yticklabels(fams[::-1], fontsize=9, color="#191919")
    ax.set_xlim(0, 1)
    ax.set_xlabel("nDCG@10 (mean, 95% interval)", color="#666666", fontsize=9)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors="#666666", length=0)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.set_title("Ranking quality by query category", loc="left", fontsize=11, color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--systems", nargs="+", default=DEFAULT_SYSTEMS, choices=list(SYSTEMS))
    p.add_argument("--llm", nargs="*", default=[], help="agent backends to score too, e.g. none ollama:qwen2.5:7b")
    p.add_argument("--agent-system", default="observer_ltr", choices=list(SYSTEMS), help="retrieval under the agent")
    p.add_argument("--key", default="main", choices=["main", "silver"])
    p.add_argument("--split", default="test", choices=["test", "dev", "all"])
    p.add_argument("--limit", type=int, help="first N questions only (a quick check)")
    a = p.parse_args()
    visits = load_visits()
    examples = load_examples(a.key, a.split)[: a.limit]
    if not examples:
        sys.exit(f"no labeled {a.split} questions in {GOLDEN.name}: import the labels with "
                 "python eval/import_category_labels.py <sheet> --write")
    key_name = "earlier reviewed silver standard (reference)" if a.key == "silver" else (
        "category query set" if GOLDEN.name == "golden_category.jsonl" else f"{GOLDEN.name} (reference key)")
    print(f"{len(examples)} questions ({key_name}, {a.split if a.key == 'main' else 'all'}), {len(visits)} visits")
    results, skipped = score_systems(a.systems, visits, examples)
    notes = {}
    if a.llm:
        agents, notes = score_agents(a.llm, visits, examples, a.agent_system)
        results.update(agents)
    if not results:
        sys.exit("no system could be scored: " + "; ".join(f"{k}: {v}" for k, v in skipped.items()))
    cats, cells, main_t, recall_t, wording_t, area_t = tables(results, examples)
    stamp = f"{datetime.now():%Y-%m-%d_%H%M%S}"
    out = ROOT / "results" / f"{stamp}_query_types.md"
    png = out.with_suffix(".png")
    drew = chart(png, cats, list(results), cells)
    caveat = []
    if a.key == "main" and a.split in ("dev", "all") and "observer_ltr" in results:
        caveat.append("The learned re-ranker was fitted and tuned on the dev questions (topic-grouped cross-validation), "
                      "so its dev scores are in-sample (optimistic). Use test for the comparison.\n")
    lines = [f"# Performance by query category, {datetime.now():%Y-%m-%d %H:%M}\n",
             f"{len(examples)} questions: {key_name}, {a.split if a.key == 'main' else 'all'}; "
             f"{len(visits)} visits; data {fingerprint()}.\n",
             "Each cell: mean nDCG@10 and its 95% bootstrap interval over the questions in that group. Overlapping "
             "intervals mean no clear difference; small groups are indicative only.\n",
             *caveat, "## nDCG@10 by category\n", *main_t, "",
             (f"![nDCG@10 by category]({png.name})\n" if drew else ""),
             "## nDCG@10 by wording (the same needs, phrased five ways)\n", *wording_t, "",
             "## nDCG@10 by topic area\n", *area_t, "",
             "## Recall@10 and MRR by category\n", *recall_t, ""]
    if skipped:
        lines += ["## Not scored\n"] + [f"- {k}: {v}" for k, v in skipped.items()] + [""]
    if notes:
        lines += ["## Agent notes\n"] + [f"- {k}: {v}" for k, v in notes.items()] + [""]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(main_t))
    print("\n".join(wording_t))
    print(f"\nwrote {out}" + (f" and {png.name}" if drew else " (pip install matplotlib for the chart)"))


if __name__ == "__main__":
    main()
