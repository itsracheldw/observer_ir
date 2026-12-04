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
    out = root / "deck"
    out.mkdir(parents=True, exist_ok=True)
    (out / "deck_inputs.md").write_text("\n".join(md), encoding="utf-8")
    atomic_write_json(out / "deck_inputs.json", J)
    return J
