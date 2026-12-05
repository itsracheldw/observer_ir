"""The data dictionary (observer_data_dic_tables_and_cols.xlsx): question text and answer labels for coded
columns. Used by the document builder and the labeling notebook alike, so both see the same labels.

Definition format: 'QUESTION ASKED - <question> MAPPING: <code>, <label> | <code>, <label> ... NOTE: <note>'.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from observer_eval.infra.guards import InputError

_CHOICE = re.compile(r"\(\s*choice\s*=\s*([^)]*)\)\s*$", re.I)


@dataclass
class ColumnInfo:
    table: str
    column: str
    question: str | None = None
    mapping: dict = field(default_factory=dict)
    checkbox_choice: str | None = None
    anchors_only: bool = False
    in_csv: bool = True


def norm_code(value) -> str:
    """'1.0' -> '1', ' 2 ' -> '2'; other text unchanged (stripped)."""
    s = str(value).strip()
    if re.fullmatch(r"-?\d+\.0+", s):
        return s.split(".")[0]
    return s


def parse_definition(defn: str):
    """(question, mapping, checkbox_choice, anchors_only) from one Definition cell."""
    text = " ".join(str(defn or "").split())
    question = None
    m = re.search(r"QUESTION ASKED\s*-\s*", text, re.I)
    if m:
        rest = text[m.end():]
        stop = len(rest)
        for marker in (" MAPPING:", "MAPPING:", " NOTE:", "NOTE:"):
            i = rest.upper().find(marker.upper())
            if i != -1:
                stop = min(stop, i)
        question = rest[:stop].strip()
    mapping, anchors_only = {}, False
    mm = re.search(r"MAPPING:\s*", text, re.I)
    if mm:
        body = text[mm.end():]
        n = body.upper().find("NOTE:")
        if n != -1:
            body = body[:n]
        items = [it.strip() for it in body.split("|") if it.strip()]
        if items and all("," not in it for it in items):
            anchors_only = True
        for it in items:
            if "," in it:
                code, label = it.split(",", 1)
                label = re.sub(r"\(required\)\s*$", "", label.strip(), flags=re.I).strip()
                mapping[norm_code(code)] = label
    choice = None
    if question:
        question = re.sub(r"\(required\)\s*$", "", question, flags=re.I).strip()
        cm = _CHOICE.search(question)
        if cm:
            choice = cm.group(1).strip()
            question = question[:cm.start()].strip()
    return question or None, mapping, choice, anchors_only


def load_dictionary(cfg) -> dict[tuple[str, str], ColumnInfo]:
    path = Path(cfg.paths.dictionary)
    if not path.exists():
        raise InputError(f"data dictionary not found: {path}")
    d = cfg.dictionary
    try:
        df = pd.read_excel(path, sheet_name=d.columns_sheet, dtype=str).fillna("")
    except ValueError as e:
        raise InputError(f"data dictionary: sheet '{d.columns_sheet}' not found") from e
    df.columns = [str(c).strip() for c in df.columns]
    missing = {d.table_col, d.column_col, d.definition_col} - set(df.columns)
    if missing:
        raise InputError(f"data dictionary sheet {d.columns_sheet}: missing columns {sorted(missing)}")
    out = {}
    for _, row in df.iterrows():
        table, col = str(row[d.table_col]).strip(), str(row[d.column_col]).strip()
        if not table or not col:
            continue
        q, mapping, choice, anchors = parse_definition(row[d.definition_col])
        in_csv = str(row.get(d.in_csv_col, "Yes")).strip().lower() in ("yes", "y", "true", "1", "")
        out[(table, col)] = ColumnInfo(table, col, q, mapping, choice, anchors, in_csv)
    return out


class Renderer:
    """Writes a coded value with its labels. Counts codes the dictionary does not describe (counts only)."""

    def __init__(self, dictionary: dict, survey_tables):
        self.dictionary = dictionary or {}
        self.survey_tables = set(survey_tables)
        self.unmapped_codes = 0
        self.undescribed_columns: set[tuple[str, str]] = set()

    def column_label(self, table: str, column: str) -> str:
        info = self.dictionary.get((table, column))
        if table in self.survey_tables:
            if info is None:
                self.undescribed_columns.add((table, column))
                return column
            if info.question:
                q = info.question + (f" ({info.checkbox_choice})" if info.checkbox_choice else "")
                return f"{column} ({q})"
        return column

    def value(self, table: str, column: str, value: str) -> str:
        info = self.dictionary.get((table, column))
        v = str(value).strip()
        if info is None:
            return v
        if info.checkbox_choice is not None:
            code = norm_code(v)
            return {"1": "1 (selected)", "0": "0 (not selected)"}.get(code, v)
        if info.mapping:
            code = norm_code(v)
            if code in info.mapping:
                return f"{code} ({info.mapping[code]})"
            self.unmapped_codes += 1
            return v
        return v


def apply_labels(renderer: "Renderer", table: str, df: pd.DataFrame, bare=()) -> pd.DataFrame:
    """The dictionary step, shared by the document builder and the labeling notebook (masterplan 2.1, 2.3):
    every coded value gets its answer label, and survey columns get their question text in the header. Concept
    ID and concept name columns and bare IDs keep their names; concept columns keep their values. Returns a copy
    whose attrs["raw_columns"] holds the original column names."""
    bare = set(bare)
    raw = list(df.columns)
    data = {}
    for c in raw:
        if c.endswith("_concept_id") or c.endswith("_concept_name"):
            data[c] = df[c].tolist()
        else:
            data[c] = [renderer.value(table, c, v) if str(v).strip() else "" for v in df[c]]
    out = pd.DataFrame(data, columns=raw)
    out.columns = [c if (c in bare or c.endswith("_concept_id") or c.endswith("_concept_name"))
                   else renderer.column_label(table, c) for c in raw]
    out.attrs["raw_columns"] = raw
    return out
