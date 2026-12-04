"""The answer key: one row per query, a query-ID column, then visit_1 ... visit_N, each cell 1, 0 or -1."""
from __future__ import annotations

import re
from pathlib import Path

from observer_eval.infra.guards import InputError
from observer_eval.io.tables import read_csv

_VISIT = re.compile(r"^visit_(\d+)$")


def visit_columns(columns) -> dict[str, int]:
    return {c: int(m.group(1)) for c in columns if (m := _VISIT.match(str(c)))}


def load_labels(cfg, queries=None, path=None) -> dict[str, dict[int, int]]:
    """{query_id: {visit_id: 1 | 0 | -1}}. Checks values and (if given) that the rows match the query file."""
    path = Path(path or cfg.paths.labels)
    if not path.exists():
        raise InputError(f"label file not found: {path}")
    df = read_csv(path)
    vcols = visit_columns(df.columns)
    if not vcols:
        raise InputError("label file: no visit_<n> columns")
    id_col = next((c for c in df.columns if c not in vcols), None)
    if id_col is None:
        raise InputError("label file: no query-ID column")
    out, bad = {}, 0
    for _, r in df.iterrows():
        qid = str(r[id_col]).strip()
        row = {}
        for c, v in vcols.items():
            s = str(r[c]).strip()
            if s in ("1", "1.0"):
                row[v] = 1
            elif s in ("0", "0.0"):
                row[v] = 0
            elif s in ("-1", "-1.0"):
                row[v] = -1
            else:
                bad += 1
        if qid in out:
            raise InputError(f"label file: duplicate query {qid}")
        out[qid] = row
    if bad:
        raise InputError(f"label file: {bad} cells are not 1, 0 or -1")
    if queries is not None:
        qids = {q.query_id for q in queries}
        missing, extra = sorted(qids - set(out)), sorted(set(out) - qids)
        if missing or extra:
            raise InputError(f"label file rows do not match the query file: {len(missing)} queries missing "
                             f"{missing[:5]}, {len(extra)} extra {extra[:5]}")
    return out


def usage_tokens(entry) -> tuple[int | None, int | None]:
    """(input, output) tokens of one labeling call from the usage log. The notebook writes the endpoint's names
    (prompt_tokens, completion_tokens) and the pipeline's (input_tokens, output_tokens); either is read."""
    if not isinstance(entry, dict):
        return None, None

    def first(*keys):
        for k in keys:
            v = entry.get(k)
            if v is not None and str(v).strip() not in ("", "None"):
                try:
                    return int(float(v))
                except (TypeError, ValueError):
                    return None
        return None
    return first("input_tokens", "prompt_tokens"), first("output_tokens", "completion_tokens")
