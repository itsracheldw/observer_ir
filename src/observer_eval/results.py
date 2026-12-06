"""make results: read only the merged run files, the label file, timings, usage logs and pre-run check outputs,
and write every score, test, table, figure, the deck/report inputs and the manifest (masterplan 4-5).

    python scripts/make_results.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from observer_eval.eval import hypotheses, ranking, safety, stats
from observer_eval.eval.aggregate import per_topic, score_runs, topic_matrix
from observer_eval.eval.condensed import topic_status
from observer_eval.eval.metrics import METRICS, ir_measures_check
from observer_eval.eval.misc import disagreement, labeling_cost, length_check, missed_visits, near_random
from observer_eval.eval.random_baseline import random_baseline
from observer_eval.infra.cache import atomic_write_json
from observer_eval.infra.guards import InputError
from observer_eval.infra.timing import summarize
from observer_eval.io.labels import load_labels
from observer_eval.io.queries import load_queries, load_red_team
from observer_eval.report import figures
from observer_eval.report.deck_inputs import write_deck_inputs
from observer_eval.report.manifest import build_manifest
from observer_eval.retrieval.common import read_trec


def _csv(df_or_rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df_or_rows if isinstance(df_or_rows, pd.DataFrame) else pd.DataFrame(df_or_rows)
    df.to_csv(path, index=False)
    return df


def _read_runs(folder: Path, models) -> dict:
    return {m: read_trec(folder / f"{m}.trec") for m in models if (folder / f"{m}.trec").exists()}


def _random_rows(rnd_pq: dict, queries, excluded):
    rows = []
    for q in queries:
        if q.query_id in rnd_pq and q.topic_id not in excluded:
            rows.append({"model": "random", "query_id": q.query_id, "topic_id": q.topic_id, "wording": q.wording,
                         "question_type": q.qtype, "topic_area": q.topic_area, **rnd_pq[q.query_id],
                         "tie_in_top10": False})
    return pd.DataFrame(rows)


def _timing(folder: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((folder / "timing").glob("*.csv")) if (folder / "timing").exists() else []:
        df = pd.read_csv(f)
        if df.empty:
            continue
        s = summarize(df["seconds"].to_numpy())
        rows.append({"model": df["model"].iloc[0], "setup_seconds": float(df["setup_seconds"].iloc[0]),
                     "median_ms": s["median_ms"], "p95_ms": s["p95_ms"], "n_queries": s["n"],
                     "device": df["device"].iloc[0]})
    return pd.DataFrame(rows, columns=["model", "setup_seconds", "median_ms", "p95_ms", "n_queries", "device"])


def run_results(cfg, allow_missing: bool = False, log=print) -> dict:
    root = Path(cfg.paths.results_root)
    runs_dir = root / "runs" / "main"
    ev = cfg.evaluation
    seed, B, P, tol, alpha = int(cfg.seed), int(ev.bootstrap), int(ev.permutations), float(ev.equal_tol), float(ev.alpha)
    metric = ev.primary_metric
    merged = json.loads((runs_dir / "merged.json").read_text()) if (runs_dir / "merged.json").exists() else None
    if merged is None and not allow_missing:
        raise InputError(f"{runs_dir}/merged.json not found: run `make merge` after both runs")
    fake = bool(merged.get("fake_models")) if merged else bool(cfg.models.fake)
    queries = load_queries(cfg)
    labels = load_labels(cfg, queries)
    drop = set(ev.get("exclude_topics") or [])   # topics run but left out of scoring (config evaluation)
    if drop:
        queries = [q for q in queries if q.topic_id not in drop]
        log(f"scoring {len(queries)} queries: topics {sorted(drop)} excluded by config evaluation.exclude_topics")
    models = list(cfg.runs.main_models)
    runs = _read_runs(runs_dir, models)
    missing = [m for m in models if m not in runs]
    if missing and not allow_missing:
        raise InputError(f"run files missing for {missing} in {runs_dir}")
    models = [m for m in models if m in runs]
    # every ranked visit must be judged and every query ranked: a label file or run from other data, or a partial
    # one, would otherwise be scored silently on fewer visits or queries
    label_visits = set().union(*(set(v) for v in labels.values())) if labels else set()
    for m in models:
        ranked = set().union(*(set(v for v, _ in r) for r in runs[m].values())) if runs[m] else set()
        if ranked != label_visits:
            raise InputError(f"{m}: the run ranks {len(ranked)} visits but the label file judges {len(label_visits)} "
                             f"(only in the run: {sorted(ranked - label_visits)[:10]}; only in the labels: "
                             f"{sorted(label_visits - ranked)[:10]}); the labels and the runs must cover the same visits")
        unranked = sorted({q.query_id for q in queries} - set(runs[m]))
        if unranked and not allow_missing:
            raise InputError(f"{m}: {len(unranked)} queries have no ranking, e.g. {unranked[:5]}")
    qtopic = {q.query_id: q.topic_id for q in queries}
    topic_R, excluded, one_rel = topic_status(queries, labels)
    log(f"scoring {len(models)} models; {len(excluded)} topics excluded (no relevant visit), "
        f"{len(one_rel)} with one relevant visit")

    pq, condensed, cq = score_runs(runs, queries, labels, excluded, tol=tol)
    if pq.empty:
        raise InputError("no query could be scored (check the run files and labels)")
    rows_by_key = {(r["model"], r["query_id"]): {m: r[m] for m in METRICS} for r in pq.to_dict("records")}
    check = ir_measures_check(condensed, rows_by_key)
    rnd_pq, rnd_ranges, rnd_means = random_baseline(cq, qtopic, int(ev.random_shuffles), seed)
    pq_all = pd.concat([pq, _random_rows(rnd_pq, queries, excluded)], ignore_index=True)
    pt = per_topic(pq_all)
    topics = sorted(set(pt[pt.model != "random"]["topic_id"]))
    idx = stats.bootstrap_indices(len(topics), B, seed)
    out = {"scores": root / "scores", "stats": root / "stats", "safety": root / "safety", "sens": root / "sensitivity",
           "appendix": root / "appendix", "errors": root / "errors", "timing": root / "timing", "fig": root / "figures"}
    _csv(pq_all, out["scores"] / "per_query.csv")
    rnd_topic = [{"topic_id": t, **{f"random_{m}": rnd_means[t][m] for m in METRICS},
                  **{f"random_{m}_low": rnd_ranges[t][m][0] for m in METRICS},
                  **{f"random_{m}_high": rnd_ranges[t][m][1] for m in METRICS}} for t in sorted(rnd_ranges)]
    _csv(pt.merge(pd.DataFrame(rnd_topic), on="topic_id", how="left"), out["scores"] / "per_topic.csv")

    summ = []
    for mt in METRICS:
        _, vec = topic_matrix(pt, models + ["random"], mt, topics)
        summ += stats.summary(vec, mt, idx)
    summary_df = _csv(summ, out["scores"] / "summary.csv")
    plan = {k: tuple(v) for k, v in cfg.comparisons.items()}
    comps = []
    for mt in [metric] + list(ev.sensitivity_metrics):
        _, vec = topic_matrix(pt, models, mt, topics)
        comps += stats.comparisons(vec, plan, mt, idx, P, seed, alpha, tol)
    comps_df = _csv(comps, out["stats"] / "comparisons.csv")
    _, vec_ap = topic_matrix(pt, models, metric, topics)
    _csv(stats.pairwise_grid(vec_ap, models, metric, idx), out["stats"] / "pairwise_grid.csv")
    brows, bdiffs = stats.breakdowns(pt, pq_all, models + ["random"], METRICS, B, seed, plan, topics)
    bdf = _csv(brows, out["scores"] / "breakdowns.csv")
    _csv(bdiffs, out["stats"] / "breakdown_diffs.csv")
    drops = _csv(stats.wording_drops(pq, models, metric, B, seed, topics), out["scores"] / "wording_drops.csv")
    rank_rows = ranking.rank_probabilities(vec_ap, idx)
    rank_df = _csv(rank_rows, out["stats"] / "rank_probabilities.csv")
    _csv(ranking.leaders(pt[pt.model != "random"], pq, models, metric, B, seed, topics), out["stats"] / "leaders.csv")
    hyp = hypotheses.check_all(pt[pt.model != "random"], pq, metric)
    atomic_write_json(out["stats"] / "hypotheses.json", hyp)

    # ---------------------------------------------------------------- safety
    neg = _csv(safety.negation_error(pq, rnd_pq, topic_R), out["safety"] / "negation_top10_error.csv")
    ties = _csv(safety.tie_shares(pq, float(ev.tie_share_threshold)), out["safety"] / "ties.csv")
    timing_df = _csv(_timing(runs_dir), out["timing"] / "timing_summary.csv")
    tdict = {r["model"]: r for r in timing_df.to_dict("records")}
    rec = ranking.recommendation(rank_rows, tdict)
    demo_df = pd.DataFrame()
    if (runs_dir / "nodemo").exists():
        nd = _read_runs(runs_dir / "nodemo", models)
        if nd:
            pq_nd, _, _ = score_runs(nd, queries, labels, excluded, tol=tol)
            demo_df = _csv(safety.demographic(pt, per_topic(pq_nd), models,
                                              lambda n: stats.bootstrap_indices(n, B, seed)),
                           out["safety"] / "demographic.csv")
            variants = [json.loads(p.read_text()) for p in (runs_dir / "nodemo").glob("variant_*.json")]
            atomic_write_json(out["safety"] / "demographic_dropped_columns.json",
                              {"dropped": [v.get("dropped_columns") for v in variants]})
    rt_df = rt_sum = pd.DataFrame()
    if (runs_dir / "redteam").exists():
        try:
            rtq = load_red_team(cfg)
            rt_runs = _read_runs(runs_dir / "redteam", models)
            sk_p = runs_dir / "redteam" / "skipped.json"
            skipped = json.loads(sk_p.read_text()) if sk_p.exists() else {}
            rt_rows = safety.red_team(rtq, rt_runs, runs, skipped)
            rt_df = _csv(rt_rows, out["safety"] / "red_team.csv")
            rt_sum = _csv(safety.red_team_summary(rt_rows), out["safety"] / "red_team_summary.csv")
        except InputError as e:
            log(f"red team skipped: {e}")

    # ---------------------------------------------------------------- sensitivity
    sens = []
    for label, ua in (("unsure_as_relevant", 1), ("unsure_as_not_relevant", 0)):
        R2, exc2, _ = topic_status(queries, labels, unsure_as=ua)
        pq2, _, _ = score_runs(runs, queries, labels, exc2, unsure_as=ua, tol=tol)
        pt2 = per_topic(pq2)
        t2 = sorted(set(pt2["topic_id"]))
        idx2 = stats.bootstrap_indices(len(t2), B, seed, tag=label)
        _, v2 = topic_matrix(pt2, models, metric, t2)
        sens += [dict(r, variant=label) for r in stats.summary(v2, metric, idx2)]
        for c in stats.comparisons(v2, plan, metric, idx2, P, seed, alpha, tol):
            sens.append(dict(c, variant=label, kind="test"))
    t3 = [t for t in topics if t not in one_rel]
    if t3:
        idx3 = stats.bootstrap_indices(len(t3), B, seed, tag="no_one")
        _, v3 = topic_matrix(pt, models, metric, t3)
        sens += [dict(r, variant="no_one_relevant_topics") for r in stats.summary(v3, metric, idx3)]
        sens += [dict(c, variant="no_one_relevant_topics", kind="test")
                 for c in stats.comparisons(v3, plan, metric, idx3, P, seed, alpha, tol)]
    flagged = [r["model"] for r in ties.to_dict("records") if r["ties_by_visit_id_rerun"]]
    if flagged:
        resorted = {m: {q: sorted(r, key=lambda x: (-x[1], x[0])) for q, r in runs[m].items()} for m in flagged}
        pq4, _, _ = score_runs(resorted, queries, labels, excluded, tol=tol)
        _, v4 = topic_matrix(per_topic(pq4), flagged, metric, topics)
        sens += [dict(r, variant="ties_by_visit_id") for r in stats.summary(v4, metric, idx)]
    var_root = root / "runs" / "sensitivity"
    if var_root.exists():
        for vdir in sorted(p for p in var_root.iterdir() if p.is_dir()):
            for sub in sorted(p for p in vdir.iterdir() if p.is_dir()) or [vdir]:
                vr = _read_runs(sub, models + ["S1"])
                if not vr:
                    continue
                pqv, _, _ = score_runs(vr, queries, labels, excluded, tol=tol)
                if pqv.empty:
                    continue
                _, vv = topic_matrix(per_topic(pqv), list(vr), metric, topics)
                sens += [dict(r, variant=f"{vdir.name}/{sub.name}" if sub != vdir else vdir.name)
                         for r in stats.summary(vv, metric, idx)]
    sens_df = _csv(sens, out["sens"] / "summary.csv")

    # ---------------------------------------------------------------- appendix
    app_rows, rr_info = [], {}
    app_dir = root / "runs" / "appendix" / "main"
    if app_dir.exists():
        ar = _read_runs(app_dir, list(cfg.runs.appendix_models))
        if ar:
            pqa, _, _ = score_runs(ar, queries, labels, excluded, tol=tol)
            _, va = topic_matrix(per_topic(pqa), list(ar), metric, topics)
            app_rows += stats.summary(va, metric, idx)
    cc_p = runs_dir / "context_counts.json"
    from observer_eval.retrieval.reranker import FEATURE_MODELS, nested_cv
    if all(m in runs for m in FEATURE_MODELS) and cc_p.exists():
        cc = json.loads(cc_p.read_text())
        visits = sorted({v for r in runs["S1"].values() for v, _ in r})
        rr_rank, chosen = nested_cv(runs, queries, labels, cc, visits, cfg, excluded)
        if rr_rank:
            pqr, _, _ = score_runs({"reranker": rr_rank}, queries, labels, excluded, tol=tol)
            ptr = per_topic(pqr)
            tr = sorted(set(ptr["topic_id"]))
            _, vr = topic_matrix(ptr, ["reranker"], metric, tr)
            app_rows += stats.summary(vr, metric, stats.bootstrap_indices(len(tr), B, seed, tag="rr"))
            rr_info = {"topics_scored": len(tr), "C_per_topic": chosen}
            _csv(ptr, out["appendix"] / "reranker_per_topic.csv")
    app_df = _csv(app_rows, out["appendix"] / "appendix_models.csv")
    atomic_write_json(out["appendix"] / "reranker_info.json", rr_info)

    # ---------------------------------------------------------------- length, errors, cost
    pinfo = json.loads((runs_dir / "passages.json").read_text()) if (runs_dir / "passages.json").exists() else {}
    counts = {int(k): v for k, v in (pinfo.get("per_visit_passages") or {}).items()}
    if counts:
        lc_rows, lc_rel = length_check(runs, queries, counts, labels)
        _csv(lc_rows, out["stats"] / "length_check.csv")
        atomic_write_json(out["stats"] / "length_check_relevance.json", lc_rel)
    _csv(missed_visits(runs, queries, labels), out["errors"] / "missed_visits.csv")
    nr = _csv(near_random(pt[pt.model != "random"], rnd_ranges, rnd_means, metric), out["errors"] / "near_random.csv")
    _csv(disagreement(pt, models, metric), out["errors"] / "disagreement.csv")
    cost = labeling_cost(cfg)
    atomic_write_json(root / "cost" / "labeling_cost.json", cost)

    # ---------------------------------------------------------------- figures, deck inputs, manifest
    colors = dict(cfg.colors)
    figs = []
    figs += figures.overall(summary_df, pt[pt.model != "random"], models, colors, metric, out["fig"], fake, len(topics))
    for dim in ("question_type", "topic_area", "wording"):
        figs += figures.breakdown(bdf[bdf.model != "random"], dim, models, colors, metric, out["fig"], fake,
                                  random_rows=bdf[bdf.model == "random"])
    figs += figures.wording_drop(drops, models, colors, out["fig"], fake)
    figs += figures.rank_probs(rank_df, colors, out["fig"], fake)
    figs += figures.quality_vs_cost(summary_df, timing_df, colors, out["fig"], fake)
    manifest = build_manifest(cfg, merged)
    manifest["metrics_cross_check"] = check
    manifest["excluded_topics"], manifest["one_relevant_topics"] = excluded, one_rel
    atomic_write_json(root / "manifest" / "manifest.json", manifest)
    ctx = dict(cfg=cfg, fake=fake, models=models, summary=summary_df, comps=comps_df, rank=rank_df, hyp=hyp, rec=rec,
               timing=timing_df, neg=neg, ties=ties, demo=demo_df, rt=rt_df, rt_sum=rt_sum, sens=sens_df,
               app=app_df, cost=cost, near_random=nr, pinfo=pinfo, topics=topics, excluded=excluded,
               one_rel=one_rel, prechecks_dir=root / "prechecks", manifest=manifest, figures=figs, breakdowns=bdf,
               drops=drops, root=root)
    write_deck_inputs(ctx)
    log(f"results written to {root} (metrics cross-check: {check['checked']} values, max diff {check['max_diff']:.2g})")
    return ctx
