"""Every number the deck and the technical report need, in one place, keyed by slide and report section:
results/deck/deck_inputs.md (to read) and deck_inputs.json (to copy from). Nothing here is typed by hand;
every value is read from the result files."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from observer_eval.infra.cache import atomic_write_json


def f(x, d=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "n/a"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    try:
        return f"{float(x):.{d}f}"
    except (TypeError, ValueError):
        return str(x)


def _load(dirpath: Path, name: str):
    p = Path(dirpath) / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _md_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_not available_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def write_deck_inputs(ctx: dict) -> dict:
    root: Path = ctx["root"]
    pre = ctx["prechecks_dir"]
    lp, dp, es = _load(pre, "label_profile"), _load(pre, "data_profile"), _load(pre, "evidence_source")
    ra, tc, isz = _load(pre, "label_repeat_agreement"), _load(pre, "token_check"), _load(pre, "input_size_check")
    summ, comps, models = ctx["summary"], ctx["comps"], ctx["models"]
    metric = ctx["cfg"].evaluation.primary_metric
    J: dict = {"fake_models": ctx["fake"], "git_commit": ctx["manifest"].get("git_commit")}
    md = ["# Deck and report inputs", ""]
    if ctx["fake"]:
        md += ["> **FIXTURE RUN WITH FAKE MODELS AND MADE-UP DATA. These numbers are not results.**", ""]
    md += [f"Commit `{J['git_commit']}` · every value below is read from `results/` (see docs/OUTPUTS.md).", ""]

    # ---- slide 4 / report 3: data and labels
    data = {}
    if dp:
        data.update({k: dp.get(k) for k in ("n_visits", "n_patients", "words_per_visit_mean", "words_per_visit_min",
                                             "words_per_visit_max", "visits_with_note", "visits_without_note")})
    if lp:
        data.update({k: lp.get(k) for k in ("relevant_min", "relevant_median", "relevant_max", "unsure_total",
                                             "topics_one_relevant", "topics_excluded")})
    data["topics_scored"] = len(ctx["topics"])
    J["slide4_data_and_labels"] = data
    md += ["## Slide 4 · The data (report §3: corpus, label profile)", ""]
    md += [f"- Visits: {data.get('n_visits', 'n/a')}; patients: {data.get('n_patients', 'n/a')}",
           f"- Words per visit: mean {f(data.get('words_per_visit_mean'), 0)} "
           f"(range {f(data.get('words_per_visit_min'), 0)}-{f(data.get('words_per_visit_max'), 0)})",
           f"- Relevant visits per topic: {data.get('relevant_min', 'n/a')}-{data.get('relevant_max', 'n/a')} "
           f"(median {data.get('relevant_median', 'n/a')}); unsure labels: {data.get('unsure_total', 'n/a')}",
           f"- Topics with one relevant visit: {data.get('topics_one_relevant', ctx['one_rel'])}",
           f"- Topics excluded (no relevant visit): {data.get('topics_excluded', ctx['excluded']) or 'none'}",
           f"- Topics scored: {len(ctx['topics'])}", ""]

    # ---- slide 7: why not SQL
    sql = {}
    if es:
        sql["pct_relevant_evidence_only_in_text"] = es.get("pct_relevant_text_only")
    if dp:
        sql.update({k: dp.get(k) for k in ("pct_visits_with_diagnoses", "pct_visits_with_procedures",
                                            "pct_visits_with_medications", "pct_visits_with_note")})
    J["slide7_why_not_sql"] = sql
    md += ["## Slide 7 · Why not just SQL?", "",
           f"- Relevant visits with evidence only in notes or transcripts: {f(sql.get('pct_relevant_evidence_only_in_text'), 1)}%",
           f"- Visits with coded diagnoses {f(sql.get('pct_visits_with_diagnoses'), 0)}%, procedures "
           f"{f(sql.get('pct_visits_with_procedures'), 0)}%, medications {f(sql.get('pct_visits_with_medications'), 0)}%", ""]

    # ---- slide 9: passages
    pinfo = ctx["pinfo"] or {}
    pas = {"passages_total": pinfo.get("passages_total"), "median_per_visit": pinfo.get("passages_median_per_visit"),
           "windows_split_for_tokens": pinfo.get("windows_split_for_tokens"),
           "longest_query_tokens": pinfo.get("longest_query_tokens")}
    if tc:
        pas.update({f"token_check_{k}": v for k, v in tc.items() if not isinstance(v, (dict, list))})
    J["slide9_passages"] = pas
    md += ["## Slide 9 · Approach: passages (report §2, masterplan 3.1)", "",
           f"- Passages: {pas['passages_total']} (median {f(pas['median_per_visit'], 1)} per visit); "
           f"windows split to fit 512 tokens: {pas['windows_split_for_tokens']}; longest query: "
           f"{pas['longest_query_tokens']} tokens", ""]

    # ---- slide 17 / report table 4
    rows = []
    for m in models + ["random"]:
        r = {"model": m}
        for mt in summ["metric"].unique():
            s = summ[(summ.model == m) & (summ.metric == mt)]
            if not s.empty:
                s = s.iloc[0]
                r[mt] = f"{f(s['mean'])} [{f(s['ci_low'])}, {f(s['ci_high'])}]" if mt == metric else f(s["mean"])
        rows.append(r)
    t4 = pd.DataFrame(rows)
    ap = summ[summ.metric == metric].set_index("model")
    best = ap.drop(index="random", errors="ignore")["mean"].idxmax() if not ap.empty else None
    head = {"best_model": best, "best_AP": float(ap.loc[best, "mean"]) if best else None,
            "best_ci": [float(ap.loc[best, "ci_low"]), float(ap.loc[best, "ci_high"])] if best else None,
            "S1_AP": float(ap.loc["S1", "mean"]) if "S1" in ap.index else None,
            "random_AP": float(ap.loc["random", "mean"]) if "random" in ap.index else None}
    J["slide17_overall"] = {"table": t4.to_dict("records"), "headline": head}
    md += ["## Slide 17 · Overall (report §7 Table 4; figure `figures/overall_AP.png`)", "",
           f"Headline: **{best}** reaches AP {f(head['best_AP'])} [{f((head['best_ci'] or [None])[0])}, "
           f"{f((head['best_ci'] or [None, None])[1])}], vs {f(head['S1_AP'])} for BM25 (S1) and "
           f"{f(head['random_AP'])} for random order.", "", _md_table(t4)]

    # ---- slide 18 / report table 5
    ct = comps[comps.metric == metric].copy() if not comps.empty else comps
    if not ct.empty:
        ct = ct.assign(comparison=ct.model_a + " vs " + ct.model_b,
                       change=ct.mean_diff.map(lambda x: f"{x:+.3f}"),
                       ci=ct.apply(lambda r: f"[{f(r.ci_low, 3)}, {f(r.ci_high, 3)}]", axis=1),
                       p_holm_=ct.p_holm.map(lambda x: f(x, 4)), won_tied_lost=ct.apply(
                           lambda r: f"{r.wins} / {r.ties} / {r.losses}", axis=1))
        t5 = ct[["id", "comparison", "change", "ci", "p_holm_", "significant", "won_tied_lost"]].rename(
            columns={"p_holm_": "p (Holm)"})
    else:
        t5 = pd.DataFrame()
    J["slide18_tests"] = t5.to_dict("records")
    md += ["## Slide 18 · Six planned tests (report §7 Table 5)", "",
           "Change in AP, paired sign-flip test over topics, Holm across the six; not significant = "
           "'no clear difference'.", "", _md_table(t5)]

    # ---- slides 19-21, 29: breakdowns and hypotheses
    hyp = ctx["hyp"]
    J["slides19_21_hypotheses"] = hyp
    md += ["## Slides 19-21, 29 · Breakdowns and hypotheses", "",
           "Figures: `figures/by_question_type.png`, `figures/by_topic_area.png`, `figures/by_wording.png`, "
           "`figures/wording_drop.png`; numbers: `scores/breakdowns.csv`, `scores/wording_drops.csv`, "
           "`stats/breakdown_diffs.csv`.", ""]
    for k, v in hyp.items():
        held = {True: "held", False: "not held", None: "not evaluated"}[v.get("held")]
        parts = []
        for a, b in (v.get("numbers") or {}).items():
            if isinstance(b, dict):
                parts.append(f"{a}: " + ", ".join(f"{k} {f(x, 3)}" for k, x in b.items()))
            else:
                parts.append(f"{a} {f(b, 3)}")
        nums = "; ".join(parts)
        md.append(f"- `{k}`: **{held}**" + (f" ({nums})" if nums else ""))
    md.append("")
    drops = ctx["drops"]
    if drops is not None and not drops.empty:
        d = drops.assign(change=drops.change_from_clinical.map(lambda x: f"{x:+.3f}"),
                         ci=drops.apply(lambda r: f"[{f(r.ci_low, 3)}, {f(r.ci_high, 3)}]", axis=1))
        md += ["Slide 20 · each model's change from clinical wording:", "",
               _md_table(d[["model", "wording", "change", "ci"]])]
        J["slide20_wording_drops"] = d[["model", "wording", "change", "ci"]].to_dict("records")

    # ---- slide 22: ranking
    rk = ctx["rank"]
    if rk is not None and not rk.empty:
        t22 = rk.assign(p_first=rk.p_first.map(lambda x: f"{100 * x:.0f}%"),
                        rank_interval=rk.apply(lambda r: f"{r.rank_ci_low:.0f}-{r.rank_ci_high:.0f}", axis=1),
                        mean_AP=rk["mean"].map(f))[["model", "p_first", "rank_interval", "mean_AP"]]
    else:
        t22 = pd.DataFrame()
    J["slide22_ranking"] = t22.to_dict("records")
    md += ["## Slide 22 · Which system leads", "", _md_table(t22)]

    # ---- slide 23 / report 9: quality vs cost
    tm = ctx["timing"]
    rec = ctx["rec"] or {}
    t7 = tm.assign(setup_min=tm.setup_seconds.map(lambda x: f(x / 60, 1)), median_ms=tm.median_ms.map(lambda x: f(x, 1)),
                   p95_ms=tm.p95_ms.map(lambda x: f(x, 1)))[["model", "setup_min", "median_ms", "p95_ms", "device"]] \
        if not tm.empty else pd.DataFrame()
    J["slide23_quality_vs_cost"] = {"recommendation": rec, "timing": t7.to_dict("records"), "labeling_cost": ctx["cost"]}
    cost = ctx["cost"] or {}
    md += ["## Slide 23 · Quality vs cost (report §9, Table 7; figure `figures/quality_vs_cost.png`)", "",
           f"- Models sharing the lead (rank interval includes 1st): {rec.get('sharing_lead')}; most often first: "
           f"{rec.get('most_often_first')} ({f(100 * (rec.get('most_often_first_p') or 0), 0)}%); fastest of the "
           f"leaders: **{rec.get('recommended_fastest_of_leaders')}** {rec.get('note', '')}",
           f"- Labeling cost (the one paid step): ${cost.get('estimated_cost_usd', 'n/a')} for "
           f"{cost.get('n_calls', 'n/a')} calls + {cost.get('repeat_calls', 'n/a')} repeat calls "
           f"({cost.get('price_source', '')})", "", _md_table(t7)]

    # ---- slide 25 / report 8: safety
    neg, ties, demo, rts = ctx["neg"], ctx["ties"], ctx["demo"], ctx["rt_sum"]
    J["slide25_safety"] = {"negation_top10_error": neg.to_dict("records") if not neg.empty else [],
                           "ties": ties.to_dict("records") if not ties.empty else [],
                           "demographic": demo.to_dict("records") if not demo.empty else [],
                           "red_team_summary": rts.to_dict("records") if rts is not None and not rts.empty else [],
                           "repeat_agreement": ra}
    md += ["## Slide 25 · Safety and limitations (report §8 Table 6, §10)", ""]
    if ra:
        md.append(f"- Repeat-run label agreement: kappa {f(ra.get('cohens_kappa'), 3)}, positive specific agreement "
                  f"{f(ra.get('positive_specific_agreement'), 3)} -> results "
                  f"{'ARE' if ra.get('preliminary') else 'are not'} called preliminary")
    md += ["", "Negation top-10 error rate:", "",
           _md_table(neg.round(3) if not neg.empty else neg), "Ties in the top 10:", "",
           _md_table(ties.round(3) if not ties.empty else ties), "Demographic check (AP with - without):", "",
           _md_table(demo.round(3) if not demo.empty else demo), "Red-team summary:", "",
           _md_table(rts.round(3) if rts is not None and not rts.empty else pd.DataFrame())]

    # ---- report 10 and appendix
    nr = ctx["near_random"]
    always = sorted(set(nr[nr.near_random].groupby("topic_id").filter(
        lambda g: len(g) == len(models)).topic_id)) if not nr.empty else []
    J["report10_errors"] = {"topics_near_random_for_every_model": always}
    md += ["## Report §10 · Error analysis", "", f"- Topics near random for every model: {always or 'none'}",
           "- Details: `errors/near_random.csv`, `errors/disagreement.csv`, `errors/missed_visits.csv` (IDs only)", ""]
    app, sens = ctx["app"], ctx["sens"]
    J["appendix_A_models"] = app.to_dict("records") if app is not None and not app.empty else []
    J["appendix_B_sensitivity"] = sens.to_dict("records") if sens is not None and not sens.empty else []
    md += ["## Appendix A · Appendix models (no p-values)", "",
           _md_table(app.round(3) if app is not None and not app.empty else pd.DataFrame()),
           "## Appendix B · Sensitivity (`sensitivity/summary.csv`)", "",
           _md_table(sens[[c for c in ("variant", "model", "id", "mean", "ci_low", "ci_high", "mean_diff", "p_holm")
                           if c in sens.columns]].round(3) if sens is not None and not sens.empty else pd.DataFrame()),
           "## Appendix C/D · per-topic scores `scores/per_topic.csv`; manifest `manifest/manifest.json`", ""]
    if isz:
        J["report3_input_size"] = isz
        md.insert(md.index("## Slide 7 · Why not just SQL?"),
                  f"- Labeling input size: largest call {isz.get('largest')} tokens, median {isz.get('median')} "
                  f"(limit {isz.get('limit')})\n")
    _supplement(ctx, J, md, ra, lp, dp)
    out = root / "deck"
    out.mkdir(parents=True, exist_ok=True)
    (out / "deck_inputs.md").write_text("\n".join(md), encoding="utf-8")
    atomic_write_json(out / "deck_inputs.json", J)
    return J


PACKAGES = ("torch", "transformers", "sentence-transformers", "medspacy", "spacy", "nltk", "ir-measures", "numpy",
            "pandas", "scipy", "scikit-learn", "matplotlib")


def _versions() -> dict:
    from importlib import metadata
    out = {}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def _read_csv(path: Path):
    return pd.read_csv(path) if Path(path).exists() else pd.DataFrame()


def _supplement(ctx, J, md, ra, lp, dp) -> None:
    """Everything else a deck placeholder or a report [x] needs (audited against final_presentation.pptx and
    final_technical_report.docx): appended to deck_inputs.md / .json by slide and section."""
    from observer_eval.io.queries import load_queries
    cfg, root, models = ctx["cfg"], ctx["root"], ctx["models"]
    metric = cfg.evaluation.primary_metric
    summ, rec = ctx["summary"], ctx["rec"] or {}
    try:
        queries = load_queries(cfg)
    except Exception:  # noqa: BLE001 - the deck file must still be written
        queries = []
    clinical = {q.topic_id: q.text for q in queries if q.wording == "clinical"}
    md += ["---", "", "# Supplement: every remaining placeholder in the deck and the report", ""]

    # slide 4 / report 3: corpus detail
    corpus = {k: (dp or {}).get(k) for k in ("visits_with_note", "visits_without_note", "visits_with_labs",
                                              "lab_rows_per_visit_median", "lab_rows_per_visit_max",
                                              "unmapped_codes", "undescribed_survey_columns", "missing_concepts")}
    J["slide4_corpus_detail"] = corpus
    nn = corpus.get("visits_without_note") or []
    md += ["## Slide 4 / report §3 · Corpus detail", "",
           f"- Visits with a clinic note: {corpus.get('visits_with_note', 'n/a')}; without: {len(nn)} "
           f"(visit IDs {nn})",
           f"- Visits with labs in the window: {corpus.get('visits_with_labs', 'n/a')}; lab rows per visit median "
           f"{corpus.get('lab_rows_per_visit_median', 'n/a')}, max {corpus.get('lab_rows_per_visit_max', 'n/a')}",
           f"- Dictionary: coded values with no label {corpus.get('unmapped_codes', 'n/a')}; survey columns not "
           f"described {corpus.get('undescribed_survey_columns', 'n/a')}; concept IDs with no name "
           f"{corpus.get('missing_concepts', 'n/a')}", ""]

    # report 3: label reliability and profile
    rel = {}
    if ra and ra.get("ok", True):
        rel = {k: ra.get(k) for k in ("n_labels", "n_visits", "share_repeat", "moved_between_1_and_0", "cohens_kappa",
                                      "positive_specific_agreement", "strict_positive_share", "preliminary",
                                      "table_rows_main_cols_repeat_order_-1_0_1")}
    J["report3_label_reliability"] = rel
    md += ["## Report §3 · Label reliability and profile (slide 25 kappa)", ""]
    if rel:
        md += [f"- {rel['n_visits']} visits relabeled ({rel['n_labels']} labels): agreement "
               f"{f(100 * rel['share_repeat'], 1)}%, Cohen's kappa {f(rel['cohens_kappa'])}, positive specific "
               f"agreement {f(rel['positive_specific_agreement'])} (strict share {f(rel['strict_positive_share'])}); "
               f"moved between 1 and 0: {rel['moved_between_1_and_0']}; preliminary: "
               f"{'YES' if rel['preliminary'] else 'no'}",
               "- 3 x 3 table (rows main, columns repeat; order -1, 0, 1): "
               f"{rel['table_rows_main_cols_repeat_order_-1_0_1']}"]
    else:
        md.append("- repeat run not available")
    if lp:
        md.append(f"- Relevant visits per topic: min {lp.get('relevant_min')}, median {lp.get('relevant_median')}, "
                  f"max {lp.get('relevant_max')}; unsure labels {lp.get('unsure_total')}; topics excluded "
                  f"{len(lp.get('topics_excluded') or [])}; one-relevant topics {lp.get('topics_one_relevant')}")
    md.append("")

    # report 3 / 9 / table 2: versions
    man = ctx["manifest"] or {}
    ver = {"python": man.get("python"), "model_revisions": man.get("model_revisions"),
           "vocab_versions": man.get("vocab_versions"), "packages": _versions(),
           "data_fingerprint": man.get("data_fingerprint"), "inputs": man.get("inputs"),
           "git_commit": man.get("git_commit")}
    J["report_versions"] = ver
    md += ["## Report §3, §9, Table 2 · Versions (licenses: see README 'Licenses')", "",
           f"- Python {ver['python']}; model revisions {ver['model_revisions']}",
           f"- Vocabularies: {ver['vocab_versions']}",
           "- Packages: " + ", ".join(f"{k} {v}" for k, v in ver["packages"].items()),
           f"- Data fingerprint (SHA-256 over the input files) `{ver['data_fingerprint']}`; inputs {ver['inputs']}",
           ""]

    # slide 15: the five wordings of the example topic
    ex = next((q.topic_id for q in queries if q.topic_id.startswith("PLN")), queries[0].topic_id if queries else None)
    wl = [{"wording": q.wording, "query_id": q.query_id, "text": q.text} for q in queries if q.topic_id == ex]
    J["slide15_example_wordings"] = {"topic_id": ex, "wordings": wl}
    md += [f"## Slide 15 · Five wordings of {ex} (from the query file)", ""]
    md += [f"- {w['wording']} ({w['query_id']}): {w['text']}" for w in wl] + [""]

    # report 7: all 15 pairs and leaders
    grid = _read_csv(root / "stats" / "pairwise_grid.csv")
    if not grid.empty:
        g = grid[grid.metric == metric]
        mat = pd.DataFrame("", index=models, columns=models)
        for _, r in g.iterrows():
            if r.model_a in mat.index and r.model_b in mat.columns:
                mat.loc[r.model_a, r.model_b] = f"{r.mean_diff:+.3f} [{f(r.ci_low, 3)}, {f(r.ci_high, 3)}]"
        J["report7_pairwise_grid"] = g.to_dict("records")
        md += ["## Report §7 · All 15 pairs (row minus column, AP, 95% CI; estimates only, no p-values)", "",
               _md_table(mat.reset_index().rename(columns={"index": "row - col"}))]
    lead = _read_csv(root / "stats" / "leaders.csv")
    if not lead.empty:
        lead = lead.assign(p_first=lead.p_first.map(lambda x: f"{100 * x:.0f}%"))
        J["report7_leaders"] = lead.to_dict("records")
        md += ["## Report §7 · Question B: leader per question type, topic area and wording", "", _md_table(lead)]
    comps = ctx["comps"]
    if comps is not None and not comps.empty:
        other = comps[comps.metric != metric]
        if not other.empty:
            o = other.assign(change=other.mean_diff.map(lambda x: f"{x:+.3f}"),
                             ci=other.apply(lambda r: f"[{f(r.ci_low, 3)}, {f(r.ci_high, 3)}]", axis=1),
                             p=other.p_holm.map(lambda x: f(x, 4)))[["id", "metric", "change", "ci", "p", "significant"]]
            J["report8_tests_other_metrics"] = o.to_dict("records")
            md += ["## Report §8 / Appendix B · The six tests with nDCG@10 and R-precision (sensitivity)", "",
                   _md_table(o)]

    # slide 23 / table 7: recommendation line and timing in seconds; measured run time
    tm = ctx["timing"]
    ap = summ[summ.metric == metric].set_index("model")
    recm = rec.get("recommended_fastest_of_leaders")
    if recm and not tm.empty and recm in set(tm.model):
        row = tm.set_index("model").loc[recm]
        J["slide23_recommended"] = {"model": recm, "AP": float(ap.loc[recm, "mean"]) if recm in ap.index else None,
                                    "median_seconds_per_query": float(row.median_ms) / 1000,
                                    "setup_minutes": float(row.setup_seconds) / 60}
        r = J["slide23_recommended"]
        md += ["## Slide 23 · Recommended box", "",
               f"- Recommended: **{recm}** · AP {f(r['AP'])} · per query {f(r['median_seconds_per_query'], 3)} s · "
               f"one-time setup {f(r['setup_minutes'], 1)} min", ""]
    if not tm.empty:
        t7 = tm.assign(setup=tm.setup_seconds.map(lambda x: f"{x / 60:.1f} min"),
                       median_s=tm.median_ms.map(lambda x: f"{x / 1000:.3f} s"),
                       p95_s=tm.p95_ms.map(lambda x: f"{x / 1000:.3f} s"))[["model", "setup", "median_s", "p95_s",
                                                                            "n_queries", "device"]]
        J["report9_table7_seconds"] = t7.to_dict("records")
        md += ["## Report §9 · Table 7 in the report's units", "", _md_table(t7)]
    runs = []
    for dpath in sorted((root / "runs").glob("*/*_done.json")):
        try:
            d = json.loads(dpath.read_text())
            t0, t1 = pd.Timestamp(d["started"]), pd.Timestamp(d["finished"])
            runs.append({"run": d.get("run", dpath.parent.name), "models": ",".join(d.get("models", [])),
                         "device": d.get("device"), "hours": round((t1 - t0).total_seconds() / 3600, 3)})
        except Exception:  # noqa: BLE001
            continue
    J["report9_measured_runs"] = runs
    if runs:
        md += ["## Report §9 · Measured wall-clock per run (GPU hours used)", "", _md_table(pd.DataFrame(runs)),
               f"- Total: {sum(r['hours'] for r in runs):.2f} h of the {cfg.runs.gpu_budget_hours} h budget", ""]

    # slide 24 / report 10: works well, known failure, disagreement, missed visits
    pt = _read_csv(root / "scores" / "per_topic.csv")
    if not pt.empty and recm:
        sub = pt[(pt.model == recm) & (pt.metric == metric)] if "metric" in pt.columns else pt[pt.model == recm]
        valcol = "value" if "value" in sub.columns else ("mean" if "mean" in sub.columns else metric)
        if not sub.empty and valcol in sub.columns:
            best = sub.sort_values(valcol, ascending=False).iloc[0]
            J["slide24_works_well"] = {"topic_id": best.topic_id, "AP": float(best[valcol]),
                                       "clinical_wording": clinical.get(best.topic_id)}
            md += ["## Slide 24 · Demo examples", "",
                   f"- Works well ({recm}): {best.topic_id} '{clinical.get(best.topic_id, '')}', AP {f(best[valcol])}"]
    always = J.get("report10_errors", {}).get("topics_near_random_for_every_model") or []
    J["slide24_known_failure"] = [{"topic_id": t, "clinical_wording": clinical.get(t)} for t in always]
    md += [f"- Known failure (near random for every model): " +
           ("; ".join(f"{t} '{clinical.get(t, '')}'" for t in always) or "none"), ""]
    dis = _read_csv(root / "errors" / "disagreement.csv")
    mv = _read_csv(root / "errors" / "missed_visits.csv")
    J["report10_disagreement_top5"] = dis.head(5).to_dict("records") if not dis.empty else []
    md += ["## Report §10 · Where models disagree most (top 5 topics by AP spread)", "",
           _md_table(dis.head(5).round(3) if not dis.empty else dis)]
    if not mv.empty:
        top = (mv.groupby("visit_id").size().sort_values(ascending=False).head(10).rename("times_missed")
               .reset_index())
        J["report10_most_missed_visits"] = top.to_dict("records")
        md += ["Relevant visits most often ranked below R (visit IDs, over models and topics):", "", _md_table(top)]

    # table 6 findings in one line each
    neg, ties, demo = ctx["neg"], ctx["ties"], ctx["demo"]
    rt = ctx["rt"]
    find = {}
    if neg is not None and not neg.empty:
        find["negation"] = "; ".join(f"{r.model} {f(r.top10_error_rate)}" for r in neg.itertuples()) + \
            f" (best possible {f(neg.best_possible.iloc[0])}, random {f(neg.random.iloc[0])})"
    if demo is not None and not demo.empty:
        find["demographic"] = "; ".join(f"{r.model} {r.mean_diff:+.3f} [{f(r.ci_low, 3)}, {f(r.ci_high, 3)}]"
                                        for r in demo.itertuples())
    if rt is not None and not rt.empty:
        nq = rt.query_id.nunique()
        ncat = rt.category.nunique()
        skipped = rt[~rt.scored.astype(bool)].groupby("model").query_id.nunique().to_dict()
        flag = rt[rt.scored.astype(bool)].groupby("model").flagged_low.mean().round(2).to_dict()
        find["red_team"] = (f"{nq} queries in {ncat} categories; not scored per model {skipped or 'none'}; "
                            f"share flagged low-scoring per model {flag}")
        J["slide25_red_team_counts"] = {"n_queries": nq, "n_categories": ncat, "not_scored": skipped}
    if ties is not None and not ties.empty:
        thr = float(cfg.evaluation.get("tie_share_threshold", 0.10))
        find["ties"] = "; ".join(f"{r.model} {100 * r.share_queries_tie_top10:.0f}%" for r in ties.itertuples()) + \
            f" (rerun with ties by visit ID where above {thr:.0%})"
    lc = _read_csv(root / "stats" / "length_check.csv")
    lcr = _load(root / "stats", "length_check_relevance")
    if not lc.empty:
        find["length"] = "; ".join(f"{r.model} {f(r.spearman_passages_vs_rank)}" for r in lc.itertuples()) + \
            (f" (passages vs relevant topics {f((lcr or {}).get('spearman_passages_vs_topics_relevant'))})")
    sens = ctx["sens"]
    if sens is not None and not sens.empty and "variant" in sens.columns:
        for v, key in (("unsure_as_relevant", "unsure"), ("no_one_relevant_topics", "one_relevant")):
            s2 = sens[(sens.variant == v) & sens.model.notna() & sens["mean"].notna()]
            if not s2.empty:
                find[key] = f"{v}: " + "; ".join(f"{r.model} {f(r.mean)}" for r in s2.itertuples())
    find["privacy"] = "outputs hold IDs and numbers only; run `make check-notes` before every commit"
    J["report8_table6_findings"] = find
    md += ["## Report §8 Table 6 · Findings column", ""] + [f"- **{k}**: {v}" for k, v in find.items()] + [""]
