"""Every output file from the run files, labels and usage logs (protocol section 7, steps 14-18; docs/OUTPUTS.md).

    python scripts/make_outputs.py

Run it after scripts/run_models.py (and its --no-demographics run). It never runs a model: it reads results/runs/,
the label file, data/red_team_queries.csv and the labeling usage logs, and writes results/metrics, stats, safety,
sensitivity, appendix, errors, ranking, timing/labeling_cost.json, headline.json and figures. A step whose inputs
are missing is skipped with a note. Prints numbers and file names only.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval import reports, reranker, safety, scoring, sensitivity, stats  # noqa: E402
from pipeline import config  # noqa: E402
from pipeline.queries import load_queries  # noqa: E402
from pipeline.ranking import tie_order  # noqa: E402


def say(text):
    print(text, flush=True)


def main(argv=None):
    import argparse
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
                            ).parse_args(argv)
    queries = load_queries()
    if not config.LABELS_CSV.exists():
        say(f"No label file at {config.show(config.LABELS_CSV)}: nothing to score.")
        return 1
    labels = scoring.load_labels()
    models = [*config.MAIN_MODELS, *config.APPENDIX_MODELS]
    out = config.REPORTS_DIR

    say("1. Scores (results/metrics)")
    q_rows, t_rows, random, exclude, runs = scoring.score_all(models, queries, labels)
    missing = [m for m in config.MAIN_MODELS if m not in runs]
    say(f"   models scored: {', '.join(runs) or 'none'}; topics excluded (no relevant visit): {exclude or 'none'}")
    if missing:
        say(f"   main models without a run file: {', '.join(missing)}")
    if not runs:
        return 1
    check = scoring.ir_measures_check(runs, labels)
    say(f"   ir-measures agrees with eval/metrics.py: {check['agree']} "
        f"(largest difference {max(check['max_abs_diff'].values()):.2e} over {check['n_model_queries']} model-queries)")

    say("2. Intervals, tests, breakdowns, predictions (results/metrics, results/stats)")
    ts, tables = stats.run_stats(q_rows, random)
    if ts.incomplete:
        say(f"   left out of every table, no score for every query (partial or leftover run files): "
            f"{', '.join(ts.incomplete)}")
    for r in tables["comparisons"]:
        if r["metric"] == config.PRIMARY_METRIC:
            say(f"   {r['id']} {r['model_a']} - {r['model_b']}: {r['mean_diff']:+.3f} "
                f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}], p_holm {r['p_holm']:.4f}, "
                f"W/T/L {r['wins']}/{r['ties']}/{r['losses']}")
    say("   predictions held: " + ", ".join(f"{k} {v['held']}" for k, v in tables["predictions"].items()))

    say("3. Safety (results/safety)")
    neg = safety.negation_false_hits(ts, labels, queries)
    tie_rows = safety.ties(q_rows)
    demo = []
    nodemo = scoring.load_runs(config.MAIN_MODELS, prefix="nodemo_")
    if nodemo:
        ts_without = stats.TopicScores(scoring.per_query(nodemo, queries, labels, None, exclude))
        demo = safety.demographics(ts, ts_without, stats.resamples(len(ts.topics)))
    else:
        say("   no nodemo_<model>.run files: demographic check skipped (run_models.py --no-demographics)")
    rt_rows = safety.load_red_team_rows()
    rt_runs = scoring.load_runs(config.MAIN_MODELS, prefix="redteam_")
    rt = safety.red_team(rt_rows, rt_runs, runs) if rt_rows and rt_runs else []
    if not rt:
        say("   red-team scoring skipped (no red-team CSV or no redteam_<model>.run files)")
    safety.write_safety(out / "safety", neg, tie_rows, demo, rt, safety.red_team_summary(rt))
    for r in tie_rows:
        if r["id_order_rerun_needed"]:
            say(f"   {r['model']}: ties in the top 10 on {r['share_queries_tie_top10']:.0%} of queries "
                "(over 10%: see ties_by_visit_id in results/sensitivity)")

    say("4. Sensitivity (results/sensitivity)")
    _, conclusions = sensitivity.run_sensitivity(runs, queries, labels, tables["comparisons"])
    changed = [f"{r['variant']}/{r['comparison_id']}" for r in conclusions if r["same_conclusion_as_main"] is False]
    say(f"   conclusions that change: {changed or 'none'}")

    say("5. Supervised re-ranker (results/appendix)")
    counts = reranker.load_context_counts()
    scored = {q.query_id for q in queries if q.topic_id not in exclude}
    complete = all(ts.has(m) for m in config.MAIN_MODELS)
    if counts is None or missing or not complete or not scored <= set(counts):
        counts = None
        say("   skipped: needs all five main models scored on every query and results/runs/context_counts.json "
            "covering every query (rerun run_models.py with S2 if the file is from a smoke run)")
    else:
        visits = sorted(next(iter(labels.values())))
        ties = tie_order([q.query_id for q in queries], visits)
        rows = reranker.nested_cv(runs, counts, queries, labels, ties, exclude=exclude)
        reranker.write_reranker(rows)
        if rows:
            say(f"   mean AP over {len(rows)} topics: {sum(r['AP'] for r in rows) / len(rows):.3f}")
    appendix = [r for r in tables["summary"] if r["model"] in config.APPENDIX_MODELS]
    if appendix:
        scoring.write_rows(out / "appendix" / "ablations.csv", appendix,
                           ["model", "metric", "mean", "ci_low", "ci_high", "n_topics"])

    say("6. Cost (results/timing)")
    cost = reports.labeling_cost()
    if cost:
        (out / "timing").mkdir(parents=True, exist_ok=True)
        (out / "timing" / "labeling_cost.json").write_text(json.dumps(cost, indent=1), encoding="utf-8")
        say(f"   labeling: {cost['n_calls']} calls, {cost['input_tokens']:,} input and {cost['output_tokens']:,} "
            f"output tokens, about {cost['estimated_cost_usd']} USD at public prices")
    else:
        say("   labeling usage log not found: labeling_cost.json skipped")
    timing = reports.read_timing()

    say("7. Errors, ranking, headline (results/errors, results/ranking, results/headline.json)")
    scoring.write_rows(out / "errors" / "hard_topics.csv", reports.hard_topics(ts, random),
                       ["topic_id", "model", "AP", "random_AP", "random_AP_low", "random_AP_high",
                        "near_random"])
    scoring.write_rows(out / "errors" / "disagreement.csv", reports.disagreement(ts),
                       ["topic_id", "question_type", "topic_area", "AP_min", "AP_max", "AP_spread",
                        "best_model", "worst_model"])
    scoring.write_rows(out / "errors" / "missed_visits.csv",
                       reports.missed_visits(runs, queries, labels, exclude),
                       ["visit_id", "topic_id", "n_models_missed"])
    rank_rows, leaders = reports.ranking_tables(ts)
    scoring.write_rows(out / "ranking" / "rank_probs.csv", rank_rows,
                       ["model", "p_first", "rank_ci_low", "rank_ci_high"])
    scoring.write_rows(out / "ranking" / "leaders.csv", leaders,
                       ["dimension", "level", "leading_model", "p_first"])
    head = reports.headline(tables["summary"], rank_rows, timing)
    (out / "headline.json").write_text(json.dumps(head, indent=1), encoding="utf-8")
    say(f"   leading: {[b['model'] for b in head['best_models']]}; recommended: {head.get('recommended_model')}")

    say("8. Figures (results/figures)")
    figs = reports.figures(tables["summary"], tables["breakdowns"], timing, len(ts.topics), rank_rows=rank_rows)
    say(f"   {len(figs)} figures")

    files = []
    if out.resolve().is_relative_to(config.ROOT):
        files = sorted(str(p.resolve().relative_to(config.ROOT)) for p in out.rglob("*")
                       if p.is_file() and p.suffix in (".csv", ".json", ".svg")
                       and "runs" not in p.relative_to(out).parts)
    privacy = None
    if files:
        say("9. Privacy check on the written files")
        res = subprocess.run([sys.executable, str(config.ROOT / "scripts" / "check_no_notes.py"), *files],
                             cwd=config.ROOT, capture_output=True, text=True)
        say("   " + (res.stdout.strip().splitlines() or ["(no output)"])[-1])
        privacy = {"pass": res.returncode == 0, "files_checked": len(files),
                   "report": res.stdout.strip().splitlines()}     # file names and counts only

    manifest = out / "manifest.json"
    current = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    current.update({
        "metrics_cross_check": {"pass": check["agree"], "largest_difference": max(check["max_abs_diff"].values()),
                                "by_metric": check["max_abs_diff"], "n_model_queries": check["n_model_queries"]},
        "optional_runs": [m for m in config.APPENDIX_MODELS if m in runs],
        "privacy_check": privacy,
        "outputs": {"topics_excluded": exclude, "models_scored": list(runs), "demographic_check": bool(demo),
                    "red_team_scored": bool(rt), "reranker_cv": counts is not None and not missing,
                    "seed": config.SEED, "bootstrap_resamples": config.BOOTSTRAP_RESAMPLES,
                    "permutations": config.PERMUTATIONS, "random_baseline_shuffles": config.RANDOM_BASELINE_SHUFFLES}})
    manifest.write_text(json.dumps(current, indent=1), encoding="utf-8")
    say("Done. Before committing results, run python scripts/check_no_notes.py on what you stage.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
