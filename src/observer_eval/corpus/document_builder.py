"""Build each visit's text (masterplan 3.1). One builder serves every model and the labeling notebook's table
preparation, so the labeler and the models see the same fields.

    builder = CorpusBuilder(cfg, tables, transcripts, dictionary)
    builder.visit_tables(7)      # {table: DataFrame} for visit 7, labels added (what the labeler gets)
    builder.document(7)          # VisitDoc with its sources (what the models read)
"""
from __future__ import annotations

import html
import re
from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd

from observer_eval.io.dictionary import Renderer
from observer_eval.io.labs_window import window_labs

_TAG = re.compile(r"<[^>]+>")


@dataclass
class Source:
    kind: str            # note | transcript | structured | survey_patient | survey_provider | lab
    name: str            # e.g. note-2, transcript, structured
    lines: list          # one entry per line; a note is [header, text]
    line_based: bool     # True: pack whole lines into passages; False: word windows over the text


@dataclass
class VisitDoc:
    visit_id: int
    sources: list


@dataclass
class CorpusReport:
    n_visits: int = 0
    visits_without_note: list = field(default_factory=list)
    visits_without_transcript: list = field(default_factory=list)
    transcripts_without_visit: list = field(default_factory=list)
    visits_without_survey: dict = field(default_factory=dict)
    missing_concepts: int = 0
    unmapped_codes: int = 0
    undescribed_survey_columns: int = 0
    labs_without_date: int = 0
    dropped_columns: dict = field(default_factory=dict)
    duplicate_visit_ids: int = 0

    def as_dict(self):
        return {k: v for k, v in self.__dict__.items()}


def clean_note_text(text: str) -> str:
    t = html.unescape(str(text))
    t = _TAG.sub(" ", t)
    t = html.unescape(t)
    return " ".join(t.split())


def _int_or_none(v):
    s = str(v).strip()
    if re.fullmatch(r"-?\d+(\.0+)?", s):
        return int(float(s))
    return None


class CorpusBuilder:
    def __init__(self, cfg, tables: dict, transcripts: dict, dictionary: dict | None,
                 demographic: bool = False, no_affect: bool = False):
        self.cfg, self.t = cfg, cfg.tables
        self.tables, self.transcripts = tables, transcripts
        self.renderer = Renderer(dictionary or {}, cfg.tables.survey_tables)
        self.demographic, self.no_affect = demographic, no_affect
        self.report = CorpusReport()
        self.bare = set(self.t.bare_ids)
        vt = tables[self.t.visit_table]
        ids = [_int_or_none(v) for v in vt[self.t.visit_key]]
        self.report.duplicate_visit_ids = len(ids) - len(set(ids))
        self.visit_rows = {}
        for (_, row), vid in zip(vt.iterrows(), ids):
            if vid is not None and vid not in self.visit_rows:
                self.visit_rows[vid] = row
        self.visit_ids = sorted(self.visit_rows)
        self.report.n_visits = len(self.visit_ids)
        self.by_visit = {}
        for name in self.t.per_visit_tables:
            groups = defaultdict(list)
            df = tables[name]
            for i, v in enumerate(df[self.t.visit_fk]):
                vid = _int_or_none(v)
                if vid is not None:
                    groups[vid].append(i)
            self.by_visit[name] = (df, groups)
        self.persons = self._index(self.t.person_table, self.t.person_key)
        self.providers = self._index(self.t.provider_table, self.t.provider_key)
        labs = tables[self.t.labs.table]
        self.labs = labs
        self.labs_by_person = defaultdict(list)
        for i, p in enumerate(labs[self.t.person_fk]):
            self.labs_by_person[str(p).strip()].append(i)
        ct = tables[self.t.concept_table]
        self.concepts = {str(a).strip(): str(b) for a, b in zip(ct[self.t.concept_id], ct[self.t.concept_name])}
        self.report.transcripts_without_visit = sorted(set(transcripts) - set(self.visit_ids))
        self._dropped = defaultdict(set)

    # ---------------------------------------------------------------- shared table preparation

    def _index(self, table, key):
        df = self.tables[table]
        return {str(k).strip(): row for k, row in df.set_index(df[key].astype(str).str.strip(),
                                                                drop=False).iterrows()}

    def _drop_demographic(self, table: str, df: pd.DataFrame) -> pd.DataFrame:
        if not self.demographic:
            return df
        d = self.cfg.demographic
        cols = []
        if table in (self.t.person_table, self.t.provider_table):
            cols = [c for c in d.person_provider_columns if c in df.columns]
        elif table == "patient_survey":
            cols = [c for c in d.patient_survey_columns if c in df.columns]
        for c in cols:
            self._dropped[table].add(c)
        return df.drop(columns=cols)

    def _render(self, table: str, df: pd.DataFrame) -> pd.DataFrame:
        """Concept names next to every *_concept_id; codes with their labels; survey headers with questions."""
        df = self._drop_demographic(table, df.copy())
        cols = []
        data = {}
        for c in df.columns:
            if c.endswith("_concept_id"):
                cols.append(c)
                data[c] = df[c].tolist()
                name_col = c[: -len("_concept_id")] + "_concept_name"
                names = []
                for v in df[c]:
                    key = str(v).strip()
                    if key and key not in self.concepts:
                        self.report.missing_concepts += 1
                    names.append(self.concepts.get(key, "") if key else "")
                cols.append(name_col)
                data[name_col] = names
            else:
                cols.append(c)
                data[c] = [self.renderer.value(table, c, v) if str(v).strip() else "" for v in df[c]]
        out = pd.DataFrame(data, columns=cols)
        out.columns = [self.renderer.column_label(table, c) if c in df.columns and c not in self.bare
                       and not c.endswith("_concept_id") else c for c in cols]
        out.attrs["raw_columns"] = cols
        return out

    def visit_tables(self, vid: int) -> dict[str, pd.DataFrame]:
        """Every table's rows for one visit, rendered as the labeler sees them (bare IDs kept)."""
        out = {}
        vrow = self.visit_rows[vid]
        out[self.t.visit_table] = self._render(self.t.visit_table, vrow.to_frame().T)
        pid = str(vrow.get(self.t.person_fk, "")).strip()
        prid = str(vrow.get(self.t.provider_fk, "")).strip()
        for table, idx, key in ((self.t.person_table, self.persons, pid),
                                (self.t.provider_table, self.providers, prid)):
            if key in idx:
                out[table] = self._render(table, idx[key].to_frame().T)
        for name in self.t.per_visit_tables:
            df, groups = self.by_visit[name]
            rows = groups.get(vid, [])
            if rows:
                out[name] = self._render(name, df.iloc[rows])
        lab_rows = self.labs.iloc[self.labs_by_person.get(pid, [])]
        windowed, no_date = window_labs(lab_rows, vrow.get(self.t.visit_date, ""), self.cfg)
        self._labs_no_date = no_date
        if windowed is not None and len(windowed):
            out[self.t.labs.table] = self._render(self.t.labs.table, windowed)
        return out

    # ---------------------------------------------------------------- the models' text

    def _lines(self, df: pd.DataFrame) -> list[list[str]]:
        """'column: value' lines per row, without bare IDs and (by default) without empty values."""
        raw = df.attrs.get("raw_columns", list(df.columns))
        rows = []
        for _, r in df.iterrows():
            lines = []
            for shown, rawc in zip(df.columns, raw):
                if rawc in self.bare or rawc.endswith("_concept_id"):
                    continue
                v = str(r[shown]).strip()
                if not v and self.t.skip_empty_values:
                    continue
                lines.append(f"{shown}: {v}")
            rows.append(lines)
        return rows

    def document(self, vid: int) -> VisitDoc:
        tabs = self.visit_tables(vid)
        self.report.labs_without_date += getattr(self, "_labs_no_date", 0)
        sources = []
        nt = self.t.note
        if "note" in tabs:
            notes = self.by_visit["note"][0].iloc[self.by_visit["note"][1][vid]]
            order = sorted(range(len(notes)), key=lambda i: (
                0 if re.search(nt.progress_pattern, str(notes.iloc[i].get(nt.type, "")), re.I) else 1,
                str(notes.iloc[i].get(nt.date, "")), i))
            first = [nt.date, nt.type, nt.status]
            head_cols = [c for c in first if c in notes.columns] + [
                c for c in notes.columns if c not in first and c != nt.text and c not in self.bare
                and not c.endswith("_concept_id")]
            for k, i in enumerate(order, 1):
                r = notes.iloc[i]
                header = "; ".join(f"{c}: {str(r.get(c, '')).strip()}" for c in head_cols
                                   if str(r.get(c, "")).strip() or c in first)
                text = clean_note_text(r.get(nt.text, ""))
                if text:
                    sources.append(Source("note", f"note-{k}", [header, text], False))
        else:
            self.report.visits_without_note.append(vid)
        tr = self.transcripts.get(vid)
        if tr is not None and len(tr):
            lines = []
            for _, r in tr.iterrows():
                text = " ".join(str(r["Transcript"]).split())
                if not text:
                    continue
                line = f"{str(r['Timestamp']).strip()} {str(r['Speaker']).strip()}: {text}"
                tags = [f"{k}: {str(r[k]).strip()}" for k in ("Affect", "Proficiency") if str(r[k]).strip()]
                if tags and not self.no_affect:
                    line += " [" + "; ".join(tags) + "]"
                lines.append(line)
            if lines:
                sources.append(Source("transcript", "transcript", lines, True))
        else:
            self.report.visits_without_transcript.append(vid)
        struct = []
        for table in [self.t.visit_table, self.t.person_table, self.t.provider_table, *self.t.structured_tables]:
            if table in tabs:
                for lines in self._lines(tabs[table]):
                    if lines:
                        struct.append(f"[{table}]")
                        struct.extend(lines)
        if struct:
            sources.append(Source("structured", "structured", struct, True))
        for table, kind in (("patient_survey", "survey_patient"), ("provider_survey", "survey_provider")):
            if table in tabs:
                lines = [ln for row in self._lines(tabs[table]) for ln in row]
                if lines:
                    sources.append(Source(kind, kind, lines, True))
            else:
                self.report.visits_without_survey.setdefault(table, []).append(vid)
        if self.t.labs.table in tabs:
            lab_lines = ["; ".join(row) for row in self._lines(tabs[self.t.labs.table]) if row]
            if lab_lines:
                sources.append(Source("lab", "lab", lab_lines, True))
        return VisitDoc(vid, sources)

    def build(self) -> dict[int, VisitDoc]:
        docs = {vid: self.document(vid) for vid in self.visit_ids}
        self.report.unmapped_codes = self.renderer.unmapped_codes
        self.report.undescribed_survey_columns = len(self.renderer.undescribed_columns)
        self.report.dropped_columns = {k: sorted(v) for k, v in self._dropped.items()}
        return docs
