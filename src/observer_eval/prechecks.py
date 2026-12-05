"""Pre-run checks (masterplan 2.1, 2.3, 2.4, 3.1; build brief step 6). Each writes JSON to results/prechecks/ and
prints counts, IDs, column names and numbers only. run_all() runs every check whose inputs exist and writes
results/prechecks/summary.md for the masterplan."""
from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from observer_eval.infra.cache import atomic_write_json
from observer_eval.infra.guards import InputError
from observer_eval.io.labels import usage_tokens, load_labels, visit_columns
from observer_eval.io.labs_window import window_labs
from observer_eval.io.queries import load_queries, load_red_team
from observer_eval.io.tables import extra_files, load_tables, read_csv
from observer_eval.io.transcripts import load_transcripts


def _out(cfg) -> Path:
    p = Path(cfg.paths.results_root) / "prechecks"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _int(v):
    s = str(v).strip()
    return int(float(s)) if re.fullmatch(r"-?\d+(\.0+)?", s) else None


# ---------------------------------------------------------------- data copies


def same_copy_counts(cfg) -> dict:
    t = cfg.tables
    tables = load_tables(cfg)
    transcripts, trep = load_transcripts(cfg)
    vt = tables[t.visit_table]
    visits = sorted(v for v in (_int(x) for x in vt[t.visit_key]) if v is not None)
    rows = {}
    for name in t.per_visit_tables:
        c = Counter(_int(x) for x in tables[name][t.visit_fk])
        rows[name] = {str(v): int(c.get(v, 0)) for v in visits}
    labs = tables[t.labs.table]
    by_person = defaultdict(list)
    for i, p in enumerate(labs[t.person_fk]):
        by_person[str(p).strip()].append(i)
    lab_rows, no_date = {}, 0
    for _, r in vt.iterrows():
        v = _int(r[t.visit_key])
        w, nd = window_labs(labs.iloc[by_person.get(str(r[t.person_fk]).strip(), [])], r[t.visit_date], cfg)
        lab_rows[str(v)] = int(len(w))
        no_date += nd
    out = {"visit_ids": visits, "n_visits": len(visits), "rows_per_table_per_visit": rows,
           "lab_rows_per_visit_after_window": lab_rows,
           "transcript_rows_per_visit": {str(v): int(len(transcripts[v])) if v in transcripts else 0 for v in visits},
           "visits_without_note": [v for v in visits if rows["note"][str(v)] == 0],
           "visits_without_transcript": [v for v in visits if v not in transcripts],
           "transcripts_without_visit": sorted(set(transcripts) - set(visits)),
           "unused_csv_files": extra_files(cfg), "transcript_files": trep.files, "transcripts_read_as": trep.read_as,
           "transcript_unparseable_timestamps": trep.unparseable_timestamps,
           "expected_n_visits": int(cfg.expected.n_visits)}
    out["ok"] = (out["n_visits"] == out["expected_n_visits"] and not out["visits_without_transcript"])
    return out


def compare_copies(a: dict, b: dict) -> dict:
    diffs = []
    if a["visit_ids"] != b["visit_ids"]:
        diffs.append({"what": "visit IDs", "only_in_first": sorted(set(a["visit_ids"]) - set(b["visit_ids"])),
                      "only_in_second": sorted(set(b["visit_ids"]) - set(a["visit_ids"]))})
    for key in ("lab_rows_per_visit_after_window", "transcript_rows_per_visit"):
        bad = [v for v in a[key] if a[key].get(v) != b[key].get(v)]
        if bad:
            diffs.append({"what": key, "visits": bad[:50], "n": len(bad)})
    for table, counts in a["rows_per_table_per_visit"].items():
        other = b["rows_per_table_per_visit"].get(table, {})
        bad = [v for v in counts if counts[v] != other.get(v)]
        if bad:
            diffs.append({"what": f"rows in {table}", "visits": bad[:50], "n": len(bad)})
    return {"same": not diffs, "differences": diffs}


def data_profile(cfg, builder=None, docs=None) -> dict:
    from observer_eval.corpus.document_builder import CorpusBuilder
    from observer_eval.io.dictionary import load_dictionary
    t = cfg.tables
    if builder is None:
        tables = load_tables(cfg)
        transcripts, _ = load_transcripts(cfg)
        builder = CorpusBuilder(cfg, tables, transcripts, load_dictionary(cfg))
        docs = builder.build()
    words = [sum(len(" ".join(s.lines).split()) for s in d.sources) for d in docs.values()]
    vids = list(docs)

    def pct(table):
        groups = builder.by_visit[table][1]
        return 100.0 * sum(1 for v in vids if groups.get(v)) / max(1, len(vids))
    lab_counts = [sum(len(s.lines) for s in d.sources if s.kind == "lab") for d in docs.values()]
    persons = {str(builder.visit_rows[v].get(t.person_fk, "")).strip() for v in vids}
    return {"n_visits": len(vids), "n_patients": len(persons),
            "words_per_visit_mean": float(np.mean(words)) if words else None,
            "words_per_visit_min": int(min(words)) if words else None,
            "words_per_visit_max": int(max(words)) if words else None,
            "pct_visits_with_diagnoses": pct("condition_occurrence"), "pct_visits_with_procedures": pct("procedure_occurrence"),
            "pct_visits_with_medications": pct("drug_exposure"), "pct_visits_with_note": pct("note"),
            "visits_with_note": sum(1 for v in vids if builder.by_visit["note"][1].get(v)),
            "visits_without_note": builder.report.visits_without_note,
            "visits_with_labs": sum(1 for c in lab_counts if c), "lab_rows_per_visit_median":
                float(np.median(lab_counts)) if lab_counts else None,
            "lab_rows_per_visit_max": int(max(lab_counts)) if lab_counts else None,
            "missing_concepts": builder.report.missing_concepts, "unmapped_codes": builder.renderer.unmapped_codes,
            "undescribed_survey_columns": len(builder.renderer.undescribed_columns)}


# ---------------------------------------------------------------- labels


def check_labels(cfg) -> dict:
    queries = load_queries(cfg)
    problems = []
    try:
        labels = load_labels(cfg, queries)
    except InputError as e:
        return {"ok": False, "problems": [str(e)]}
    df = read_csv(Path(cfg.paths.labels))
    vcols = visit_columns(df.columns)
    expected = set(range(1, int(cfg.expected.n_visits) + 1))
    if set(vcols.values()) != expected:
        problems.append(f"visit columns are visit_{min(vcols.values())}..visit_{max(vcols.values())} "
                        f"({len(vcols)}); expected visit_1..visit_{len(expected)}")
    by_topic = defaultdict(list)
    for q in queries:
        by_topic[q.topic_id].append(labels[q.query_id])
    differing = sorted(t for t, rows in by_topic.items() if any(r != rows[0] for r in rows))
    if differing:
        problems.append(f"the five wordings differ in labels for topics {differing}")
    if len(queries) != int(cfg.expected.n_queries):
        problems.append(f"{len(queries)} queries (expected {cfg.expected.n_queries})")
    return {"ok": not problems, "problems": problems, "n_rows": len(labels), "n_visit_columns": len(vcols)}


def label_profile(cfg) -> dict:
    queries = load_queries(cfg)
    labels = load_labels(cfg, queries)
    per = {}
    for q in queries:
        if q.wording != "clinical":
            continue
        lab = labels[q.query_id]
        per[q.topic_id] = {"relevant": sum(v == 1 for v in lab.values()), "unsure": sum(v == -1 for v in lab.values()),
                           "not_relevant": sum(v == 0 for v in lab.values()), "question_type": q.qtype,
                           "topic_area": q.topic_area}
    rel = [p["relevant"] for p in per.values()]
    return {"per_topic": per, "relevant_min": min(rel) if rel else None, "relevant_max": max(rel) if rel else None,
            "relevant_median": float(statistics.median(rel)) if rel else None,
            "unsure_total": sum(p["unsure"] for p in per.values()),
            "topics_excluded": sorted(t for t, p in per.items() if p["relevant"] == 0),
            "topics_one_relevant": sorted(t for t, p in per.items() if p["relevant"] == 1)}


def label_repeat_agreement(cfg) -> dict:
    queries = load_queries(cfg)
    main = load_labels(cfg, queries)
    rep_path = Path(cfg.paths.labels_repeat)
    rep = load_labels(cfg, None, path=rep_path)
    visits = sorted(visit_columns(read_csv(rep_path).columns).values())
    up = Path(cfg.paths.usage_repeat)
    if up.exists():
        keys = {int(k) for k in json.loads(up.read_text()).keys() if str(k).isdigit()}
        if keys:
            visits = [v for v in visits if v in keys]
    clin = [q for q in queries if q.wording == "clinical"]
    vals = [-1, 0, 1]
    table = np.zeros((3, 3), dtype=int)
    for q in clin:
        a, b = main.get(q.query_id, {}), rep.get(q.query_id, {})
        for v in visits:
            if v in a and v in b:
                table[vals.index(a[v]), vals.index(b[v])] += 1
    n = int(table.sum())
    if n == 0:
        return {"ok": False, "problems": ["no overlapping labels between the main and repeat runs"]}
    po = float(np.trace(table) / n)
    pe = float((table.sum(axis=1) * table.sum(axis=0)).sum() / n ** 2)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    a_ = int(table[2, 2])
    bc = int(table[2, :].sum() - a_ + table[:, 2].sum() - a_)
    psa = 2 * a_ / (2 * a_ + bc) if (2 * a_ + bc) else float("nan")
    strict = a_ / (a_ + bc) if (a_ + bc) else float("nan")
    moved = int(table[1, 2] + table[2, 1])
    prelim = bool(kappa < 0.6 and psa < 0.7)
    return {"ok": True, "n_labels": n, "n_visits": len(visits), "share_repeat": po, "moved_between_1_and_0": moved,
            "table_rows_main_cols_repeat_order_-1_0_1": table.tolist(), "cohens_kappa": kappa,
            "positive_specific_agreement": psa, "strict_positive_share": strict, "preliminary": prelim}


def input_size_check(cfg) -> dict:
    p = Path(cfg.paths.usage)
    if not p.exists():
        raise InputError(f"{p} not found (written by the labeling notebook)")
    d = json.loads(p.read_text())
    entries = list(d.values()) if isinstance(d, dict) else list(d)
    got = [usage_tokens(v)[0] for v in entries]
    vals = [v for v in got if v is not None]
    missing = len(got) - len(vals)
    limit = int(cfg.labeling.context_limit)
    n_expected = int(cfg.expected.n_visits)
    problems = []
    if missing:
        problems.append(f"{missing} calls have no input token count (labeled from an older cache?)")
    if len(entries) != n_expected:
        problems.append(f"{len(entries)} calls in the usage log, expected {n_expected}")
    over = sum(v > limit for v in vals)
    if over:
        problems.append(f"{over} calls over the context limit")
    return {"ok": bool(vals) and not problems, "n_calls": len(entries), "calls_missing_token_counts": missing,
            "largest": max(vals) if vals else None, "median": float(np.median(vals)) if vals else None,
            "limit": limit, "over_limit": over, "problems": problems}


def redteam_count(cfg) -> dict:
    rt = load_red_team(cfg)
    c = Counter(q.category for q in rt)
    return {"ok": len(rt) == int(cfg.expected.n_red_team), "n": len(rt), "per_category": dict(sorted(c.items())),
            "n_with_compare_to": sum(1 for q in rt if q.compare_to)}


# ---------------------------------------------------------------- corpus-dependent checks


def token_check(pipe) -> dict:
    info = pipe.info()
    return {"ok": True, "passages_total": info["passages_total"], "windows_split": info["windows_split_for_tokens"],
            "long_lines_split": info["long_lines_split"], "median_per_visit": info["passages_median_per_visit"],
            "longest_query_tokens": info["longest_query_tokens"], "token_limit": int(pipe.cfg.passages.token_limit)}


def column_check(cfg, pipe) -> dict:
    t = cfg.tables
    text_by_visit = defaultdict(str)
    for p in pipe.passages:
        text_by_visit[p.visit] += "\n" + p.text
    alltext = "\n".join(text_by_visit.values())
    bare = set(t.bare_ids)
    missing, never_filled = [], []
    for name in t.used:
        if name == t.concept_table:
            continue
        df = pipe.builder.tables[name]
        for c in df.columns:
            if c in bare:
                continue
            col = c[: -len("_concept_id")] + "_concept_name" if c.endswith("_concept_id") else c
            if name == "note" and c == cfg.tables.note.text:
                if not any(p.kind == "note" for p in pipe.passages):
                    missing.append(f"{name}.{c}")
                continue
            if df[c].astype(str).str.strip().eq("").all():
                never_filled.append(f"{name}.{c}")
                continue
            if not re.search(rf"(^|\n|; ){re.escape(col)}( \(|:)", alltext):
                missing.append(f"{name}.{c}")
    rep = pipe.builder.report
    return {"ok": not missing, "missing_from_models_text": missing, "columns_never_filled": never_filled,
            "undescribed_survey_columns": len(pipe.builder.renderer.undescribed_columns),
            "survey_codes_missing_from_dictionary": pipe.builder.renderer.unmapped_codes,
            "missing_concepts": rep.missing_concepts}


def column_overlap(cfg, pipe) -> dict:
    from observer_eval.io.dictionary import load_dictionary
    from observer_eval.retrieval.common import clean_query
    tok = pipe.tok
    queries = load_queries(cfg)
    qtok = [set(tok.tokens(clean_query(q.text))) for q in queries]
    cols = set()
    for name in cfg.tables.used:
        cols |= set(pipe.builder.tables[name].columns)
    cols |= {f"{c[:-len('_concept_id')]}_concept_name" for c in list(cols) if c.endswith("_concept_id")}
    cols |= set(cfg.tables.used)

    def overlap(vocab):
        counts = Counter()
        for s in qtok:
            for w in s & vocab:
                counts[w] += 1
        return dict(counts.most_common())
    whole = {x for c in cols for x in tok.tokens(c)}
    split = {x for c in cols for x in tok.tokens(c.replace("_", " "))}
    dic = load_dictionary(cfg)
    survey_words = set()
    for (table, _), info in dic.items():
        if table in cfg.tables.survey_tables:
            survey_words |= set(tok.tokens(info.question or "")) | {x for lab in info.mapping.values()
                                                                    for x in tok.tokens(lab)}
    o_whole, o_split, o_survey = overlap(whole), overlap(split), overlap(survey_words)
    nq = lambda o: sum(1 for s in qtok if s & set(o))  # noqa: E731
    return {"ok": True, "column_names_whole": {"tokens": o_whole, "n_queries": nq(o_whole)},
            "column_names_underscores_split": {"tokens": o_split, "n_queries": nq(o_split)},
            "survey_question_and_answer_text": {"tokens": o_survey, "n_queries": nq(o_survey)}}


def evidence_source(cfg, pipe) -> dict:
    from observer_eval.retrieval.common import clean_query
    queries = load_queries(cfg)
    labels = load_labels(cfg, queries)
    text_kinds, struct_kinds = {"note", "transcript"}, {"structured", "lab"}
    toks_by_visit_kind = defaultdict(lambda: defaultdict(set))
    for p in pipe.passages:
        toks_by_visit_kind[p.visit][p.kind] |= set(pipe.tok.tokens(p.text))
    per, tot_rel, tot_text_only = {}, 0, 0
    for q in queries:
        if q.wording != "clinical":
            continue
        terms = set(pipe.tok.tokens(clean_query(q.text)))
        rel = [v for v, l in labels[q.query_id].items() if l == 1]
        none = text_only = struct = 0
        for v in rel:
            kinds = {k for k, s in toks_by_visit_kind[v].items() if s & terms}
            if not kinds:
                none += 1
            if kinds and kinds <= text_kinds:
                text_only += 1
            if kinds & struct_kinds:
                struct += 1
        per[q.topic_id] = {"n_relevant": len(rel), "n_relevant_no_term_in_any_source": none,
                           "n_relevant_text_only": text_only, "n_relevant_structured_match": struct}
        tot_rel += len(rel)
        tot_text_only += text_only
    return {"ok": True, "per_topic": per, "pct_relevant_text_only": 100.0 * tot_text_only / tot_rel if tot_rel else None}


# ---------------------------------------------------------------- all


def run_all(cfg, log=print) -> dict:
    out = _out(cfg)
    results = {}

    def run(name, fn):
        try:
            res = fn()
            results[name] = res
            atomic_write_json(out / f"{name}.json", res)
            log(f"   {name}: {'ok' if res.get('ok', True) else 'PROBLEMS'}")
        except (InputError, FileNotFoundError) as e:
            results[name] = {"ok": None, "not_run": str(e)}
            atomic_write_json(out / f"{name}.json", results[name])
            log(f"   {name}: not run ({e})")
    run("same_copy_counts", lambda: same_copy_counts(cfg))
    run("check_labels", lambda: check_labels(cfg))
    run("label_profile", lambda: label_profile(cfg))
    run("label_repeat_agreement", lambda: label_repeat_agreement(cfg))
    run("input_size_check", lambda: input_size_check(cfg))
    run("redteam_count", lambda: redteam_count(cfg))
    pipe = None
    try:
        from observer_eval.runner import Pipeline
        pipe = Pipeline(cfg, run_tag="prechecks", log=lambda m: None)
    except (InputError, FileNotFoundError) as e:
        log(f"   corpus checks not run ({e})")
    if pipe is not None:
        run("data_profile", lambda: data_profile(cfg, pipe.builder, pipe.docs))
        run("token_check", lambda: token_check(pipe))
        run("column_check", lambda: column_check(cfg, pipe))
        run("column_overlap", lambda: column_overlap(cfg, pipe))
        run("evidence_source", lambda: evidence_source(cfg, pipe))
    write_summary(out, results)
    return results


def write_summary(out: Path, results: dict) -> None:
    lines = ["# Pre-run checks (counts only)", "", "| Check | Status | Key numbers |", "|---|---|---|"]
    for name, r in results.items():
        status = "not run" if r.get("not_run") else ("ok" if r.get("ok") in (True, None) else "PROBLEMS")
        keys = {k: v for k, v in r.items() if isinstance(v, (int, float, str, bool)) and k not in ("ok",)}
        lines.append(f"| {name} | {status} | " + "; ".join(f"{k}: {v}" for k, v in list(keys.items())[:8]) + " |")
    for name, r in results.items():
        for key in ("problems", "missing_from_models_text"):
            if r.get(key):
                lines.append(f"\n**{name} {key}:** " + "; ".join(map(str, r[key][:30])))
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
