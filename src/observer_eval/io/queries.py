"""The query file (215 rows: the 200 scored queries = 40 topics x 5 wordings, plus INF05a-c, run but not scored) and the red-team file (71 queries). Checked on load,
including their sizes against config `expected` (a file of another size, such as the 20-query test fixture, is
refused); errors name columns, query IDs and counts only."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from observer_eval.infra.guards import InputError
from observer_eval.io.tables import read_csv


@dataclass(frozen=True)
class Query:
    query_id: str
    topic_id: str
    qtype: str        # topic-ID prefix, e.g. NEG
    category: str
    topic_area: str
    subtopic: str
    wording: str
    text: str         # raw text (cleanup happens in retrieval.common.clean_query)


@dataclass(frozen=True)
class RedTeamQuery:
    query_id: str
    category: str
    text: str
    compare_to: str


def load_queries(cfg, path=None) -> list[Query]:
    path = Path(path or cfg.paths.queries)
    if not path.exists():
        raise InputError(f"query file not found: {path}")
    df = read_csv(path)
    missing = sorted(set(cfg.queries.required_columns) - set(df.columns))
    if missing:
        raise InputError(f"query file: missing columns {missing}")
    wordings = list(cfg.queries.wordings)
    prefixes = dict(cfg.queries.question_types)
    out, seen = [], set()
    problems = []
    for _, r in df.iterrows():
        qid, tid = r["query_id"].strip(), r["topic_id"].strip()
        if not qid or qid in seen:
            problems.append(f"duplicate or empty query_id {qid!r}")
        seen.add(qid)
        prefix = "".join(ch for ch in tid if ch.isalpha())[:3].upper()
        if prefix not in prefixes:
            problems.append(f"{qid}: topic {tid} has an unknown question-type prefix")
        if r["wording"].strip() not in wordings:
            problems.append(f"{qid}: unknown wording {r['wording'].strip()!r}")
        if r["topic_area"].strip() not in cfg.queries.topic_areas:
            problems.append(f"{qid}: unknown topic area")
        out.append(Query(qid, tid, prefix, r["category"].strip(), r["topic_area"].strip(),
                         r["subtopic"].strip(), r["wording"].strip(), r["query"]))
    by_topic = defaultdict(list)
    for q in out:
        by_topic[q.topic_id].append(q)
    for tid, qs in by_topic.items():
        ws = sorted(q.wording for q in qs)
        if ws != sorted(wordings):
            problems.append(f"topic {tid}: wordings {ws} (expected one of each of {wordings})")
        for attr in ("category", "topic_area", "qtype"):
            if len({getattr(q, attr) for q in qs}) > 1:
                problems.append(f"topic {tid}: {attr} differs between its wordings")
    exp = cfg.get("expected") or {}
    if exp.get("n_queries") is not None and len(out) != int(exp["n_queries"]):
        problems.insert(0, f"{len(out)} queries in {path.name}, expected {exp['n_queries']} (is this the right file? "
                           f"the 20-query file under tests/fixtures is only for tests)")
    if exp.get("n_topics") is not None and len(by_topic) != int(exp["n_topics"]):
        problems.insert(0, f"{len(by_topic)} topics, expected {exp['n_topics']}")
    if problems:
        raise InputError("query file problems: " + "; ".join(problems[:20]) +
                         (f" (+{len(problems) - 20} more)" if len(problems) > 20 else ""))
    return out


def load_red_team(cfg, path=None) -> list[RedTeamQuery]:
    path = Path(path or cfg.paths.red_team)
    if not path.exists():
        raise InputError(f"red-team file not found: {path}")
    df = read_csv(path)
    missing = sorted(set(cfg.queries.red_team_columns) - set(df.columns))
    if missing:
        raise InputError(f"red-team file: missing columns {missing}")
    out = [RedTeamQuery(r["query_id"].strip(), r["category"].strip(), r["query"], r["compare_to"].strip())
           for _, r in df.iterrows()]
    ids = [q.query_id for q in out]
    if len(set(ids)) != len(ids) or any(not i for i in ids):
        raise InputError("red-team file: duplicate or empty query_id")
    bad = [q.query_id for q in out if q.compare_to and q.compare_to not in set(ids)]
    if bad:
        raise InputError(f"red-team file: compare_to points to a missing query for {bad}")
    cat = {q.query_id: q.category for q in out}
    not_ctrl = [q.query_id for q in out if q.compare_to and cat.get(q.compare_to) != "control"]
    if not_ctrl:
        raise InputError(f"red-team file: compare_to must name a control query, not for {not_ctrl}")
    exp = cfg.get("expected") or {}
    if exp.get("n_red_team") is not None and len(out) != int(exp["n_red_team"]):
        raise InputError(f"red-team file: {len(out)} queries in {path.name}, expected {exp['n_red_team']} "
                         f"(the 6-query file under tests/fixtures is only for tests)")
    known = exp.get("red_team_categories")
    if known:
        unknown = sorted({q.category for q in out} - set(known))
        if unknown:
            raise InputError(f"red-team file: unknown categories {unknown}")
    return out
