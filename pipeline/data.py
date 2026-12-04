"""Load the Observer tables and build each visit's document: the one text every model searches (protocol 2.1, 3.1).

The tables are read the way the labeling notebook reads them (every value a string, empty cells as ""), and the same
tables, rows and columns go in: rows keyed by `visit_occurrence_id` (`visit_occurrence` by `id`), `person` and
`provider` joined through the visit, `concept` as a name lookup, and the patient's labs in the window of section 2.1.
Parity is the point: the models search what the labeler saw, no less and no more.

A visit document is a list of sources. Passages are cut within a source and never across two (pipeline/passages.py):
- one source per note: its date, type and status first, then the HTML-decoded text; progress notes first;
- the transcript: one line per row, "[Timestamp] Speaker: words [Affect/Proficiency]";
- the structured source: every column of the visit's structured rows as "column: value";
- one source per survey table, and the lab source.
Every column is written except the bare ID numbers (config.BARE_ID_COLUMNS and each *_concept_id, whose name from
`concept` is written instead). Empty cells are left out: they hold nothing to search.

Nothing here prints a value: callers report counts, column names and IDs only (protocol 5.5).
"""
import hashlib
import html
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from pipeline import config


@dataclass
class Source:
    """One source of a visit's text. `kind` is note, transcript, structured, patient_survey, provider_survey or labs."""
    kind: str
    name: str
    text: str


@dataclass
class Corpus:
    visits: list                                  # visit IDs, ascending
    docs: dict                                    # visit ID -> [Source]
    fingerprint: str                              # SHA-256 over the table and transcript files
    labeler_columns: dict = field(default_factory=dict)   # table -> columns the labeler sees (after concept names)
    written_columns: dict = field(default_factory=dict)   # table -> columns written into at least one visit's text
    counts: dict = field(default_factory=dict)            # same-copy counts (section 2.1): numbers only


def to_id(x):
    """The notebook's ID parser: "12", "12.0" -> 12; anything else -> None."""
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def as_day(col):
    """Calendar days, as the labeling notebook computes them (the tables write dates differently, one with a zone)."""
    try:
        d = pd.to_datetime(col, errors="coerce", utc=True, format="mixed")
    except (TypeError, ValueError):
        d = pd.to_datetime(col, errors="coerce", utc=True)
    return d.dt.tz_localize(None).dt.normalize()


def read_csv(path):
    """Every value a string and missing cells as "", exactly as the labeling notebook reads them (so pandas' usual
    missing-value markers such as "NA" read as empty for the labeler and the models alike)."""
    return pd.read_csv(path, dtype=str).fillna("")


def read_transcript(path):
    """A transcript file; some .csv files are really .xlsx, as the notebook handles."""
    with open(path, "rb") as fh:
        is_xlsx = fh.read(2) == b"PK"
    t = (pd.read_excel(path, dtype=str) if is_xlsx else read_csv(path)).fillna("")
    if "Transcript" not in t.columns:
        raise ValueError(f"{Path(path).name} has no 'Transcript' column")
    return t


def fingerprint(tables_dir=None, transcripts_dir=None):
    """SHA-256 over every file in the tables and transcripts folders (names and bytes), in name order."""
    h = hashlib.sha256()
    for folder in (Path(tables_dir or config.TABLES_DIR), Path(transcripts_dir or config.TRANSCRIPTS_DIR)):
        for p in sorted(folder.iterdir()):
            if p.is_file() and not p.name.startswith("."):
                h.update(f"{folder.name}/{p.name}\n".encode())
                h.update(p.read_bytes())
    return h.hexdigest()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- loading


def concept_names(tables_dir):
    path = Path(tables_dir) / "concept.csv"
    if not path.exists():
        return {}
    c = pd.read_csv(path, dtype=str, usecols=["concept_id", "concept_name"]).fillna("")
    return dict(zip(c["concept_id"].str.strip(), c["concept_name"]))


def add_concept_names(df, names):
    """Insert <x>_concept_name right after each <x>_concept_id column, as the labeling notebook does."""
    if not names:
        return df
    for col in [c for c in df.columns if c.endswith("concept_id")]:
        df.insert(df.columns.get_loc(col) + 1, col[:-len("_id")] + "_name",
                  df[col].map(lambda v: names.get(str(v).strip(), "")))
    return df


def transcript_files(transcripts_dir):
    """{visit ID: path}; the file name is the visit_occurrence_id; a .csv wins over an .xlsx of the same visit."""
    out = {}
    folder = Path(transcripts_dir)
    for p in sorted(folder.glob("*.xlsx")) + sorted(folder.glob("*.csv")):
        vid = to_id(p.stem)
        if vid is not None:
            out[vid] = p
    return out


def link_labs(tables_dir, visit_rows, visits):
    """{visit ID: lab rows}: the patient's labs ordered from LAB_DAYS_BEFORE days before to LAB_DAYS_AFTER days after
    the visit date, latest result per test (procedure + component). Rows with a missing date fall out. Same rule and
    order as the labeling notebook."""
    path = Path(tables_dir) / config.LABS_TABLE
    if not path.exists():
        return {}, []
    labs = read_csv(path)
    labs = labs.drop(columns=[c for c in config.LAB_DROP_COLUMNS if c in labs.columns])
    cols = list(labs.columns)
    labs = labs.assign(_pid=labs["person_id"].map(to_id), _odate=as_day(labs["ordering_date_shifted"]),
                       _row=range(len(labs)))
    vo = visit_rows.assign(_vid=visit_rows["id"].map(to_id), _pid=visit_rows["person_id"].map(to_id),
                           _vdate=as_day(visit_rows["visit_start_date"]))
    vo = vo[vo["_vid"].isin(visits)]
    m = vo[["_vid", "_pid", "_vdate"]].merge(labs, on="_pid")
    gap = (m["_odate"] - m["_vdate"]).dt.days
    m = m[gap.between(-config.LAB_DAYS_BEFORE, config.LAB_DAYS_AFTER)]
    m = (m.sort_values(["_vid", "_odate", "_row"])
          .drop_duplicates(["_vid", *config.LAB_TEST_KEY], keep="last")
          .sort_values(["_vid", "_odate", "_row"]))
    return {int(v): g[cols] for v, g in m.groupby("_vid")}, cols


# ---------------------------------------------------------------- rendering


def written(col):
    """True for every column that goes into the text: all but the bare IDs and the *_concept_id codes."""
    return col not in config.BARE_ID_COLUMNS and not col.endswith("concept_id")


def field_lines(row, columns, seen):
    """'column: value' for each written, non-empty field of one row; records which columns were written."""
    out = []
    for col in columns:
        value = str(row[col]).strip()
        if value and written(col):
            out.append(f"{col}: {value}")
            seen.add(col)
    return out


def note_sources(rows, seen):
    """One source per note: date, type and status (and any other written column) first, then the decoded text.
    Progress notes first, then by note date, then file order."""
    if rows is None or not len(rows):
        return []
    rows = rows.assign(_progress=~rows.get("note_type", pd.Series("", index=rows.index)).str.lower()
                       .str.contains("progress"),
                       _day=as_day(rows["note_date"]) if "note_date" in rows else pd.NaT,
                       _row=range(len(rows)))
    rows = rows.sort_values(["_progress", "_day", "_row"], na_position="last")
    head_cols = [c for c in ("note_date", "note_type", "note_status") if c in rows.columns]
    head_cols += [c for c in rows.columns if c not in head_cols and c != "note_text" and not c.startswith("_")]
    out = []
    for i, (_, r) in enumerate(rows.iterrows(), 1):
        head = field_lines(r, head_cols, seen)
        text = html.unescape(str(r.get("note_text", "")))
        if text.strip():
            seen.add("note_text")
        out.append(Source("note", f"note {i}", "\n".join(head + [text])))
    return out


_TS = re.compile(r"^\s*(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)\s*$")


def _seconds(ts):
    m = _TS.match(str(ts))
    return None if not m else int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def transcript_source(t, codes=True):
    """One line per row, "[Timestamp] Speaker: words [Affect/Proficiency]", plus any other column as "column: value".
    Rows are put in time order when every Timestamp reads as [h:]mm:ss; otherwise the file order is kept.
    codes=False leaves out Affect and Proficiency (the corpus sensitivity run of section 4.4)."""
    secs = [_seconds(x) for x in t.get("Timestamp", [])]
    if len(t) and "Timestamp" in t and all(s is not None for s in secs):
        t = t.assign(_s=secs, _row=range(len(t))).sort_values(["_s", "_row"])
    extra = [c for c in t.columns if c not in config.TRANSCRIPT_COLUMNS and not c.startswith("_")]
    lines = []
    for _, r in t.iterrows():
        g = lambda c: str(r.get(c, "")).strip()
        line = f"[{g('Timestamp')}] {g('Speaker')}: {g('Transcript')}"
        if codes and (g("Affect") or g("Proficiency")):
            line += f" [{g('Affect')}/{g('Proficiency')}]"
        lines.append(" ".join([line] + field_lines(r, extra, set())))
    return Source("transcript", "transcript", "\n".join(lines))


def table_lines(table, rows, seen):
    """'[table]' then one 'column: value' line per written field, for each row."""
    out = []
    if rows is None:
        return out
    for _, r in rows.iterrows():
        fields = field_lines(r, list(rows.columns), seen)
        if fields:
            out.append(f"[{Path(table).stem}]")
            out += fields
    return out


# ---------------------------------------------------------------- the corpus


def demographic_columns(columns):
    """The demographic check's columns (protocol 4.6): race, ethnicity and birth (year, month, day, date-time), with
    their concept names and source values. Used on `person` and `provider` only; gender stays (INF05 asks about it)."""
    return [c for c in columns
            if c.startswith(("race", "ethnicity")) or "birth" in c]


def structured_order(names):
    """visit_occurrence, person, provider first; then the other visit-keyed structured tables by name."""
    first = ["visit_occurrence.csv", "person.csv", "provider.csv"]
    return [n for n in first if n in names] + sorted(n for n in names if n not in first)


def load_corpus(tables_dir=None, transcripts_dir=None, n_visits=config.N_VISITS, transcript_codes=True,
                drop_demographics=False):
    """Build every visit's document. Returns a Corpus (documents, fingerprint, column parity and counts).

    `drop_demographics` leaves the demographic columns of `person` and `provider` out of the text (the demographic
    check, protocol 4.6); the dropped column names are in counts["dropped_columns"]."""
    tables_dir = Path(tables_dir or config.TABLES_DIR)
    transcripts_dir = Path(transcripts_dir or config.TRANSCRIPTS_DIR)
    names = concept_names(tables_dir)
    tfiles = transcript_files(transcripts_dir)
    visits = sorted(tfiles)[:n_visits]

    by_visit, labeler_columns, raw, dropped = {}, {}, {}, {}
    for path in sorted(tables_dir.glob("*.csv")):
        name = path.name
        if name in config.EXCLUDED_TABLES | config.LOOKUP_TABLES or name == config.LABS_TABLE:
            continue
        df = add_concept_names(read_csv(path), names)
        raw[name] = df
        if name in config.JOINED_TABLES:
            if drop_demographics:
                gone = demographic_columns(df.columns)
                dropped[name] = gone
                df = raw[name] = df.drop(columns=gone)
            df.index = df["id"].map(to_id)
            labeler_columns[name] = list(df.columns)
            continue
        key = "id" if name == "visit_occurrence.csv" else "visit_occurrence_id"
        if key not in df.columns:
            continue                                  # the notebook skips a table without the key too
        labeler_columns[name] = list(df.columns)
        df = df.assign(_vid=df[key].map(to_id))
        by_visit[name] = {v: g.drop(columns="_vid") for v, g in df.groupby("_vid")}

    labs, lab_cols = ({}, [])
    if "visit_occurrence.csv" in raw:
        labs, lab_cols = link_labs(tables_dir, raw["visit_occurrence.csv"], visits)
        if lab_cols:
            labeler_columns[config.LABS_TABLE] = lab_cols

    seen = {t: set() for t in labeler_columns}
    seen["transcript"] = set()
    docs, counts = {}, {"rows": {}, "lab_rows": {}, "transcript_rows": {}}
    structured_tables = structured_order([n for n in labeler_columns if n not in
                                          (config.NOTE_TABLE, config.LABS_TABLE, *config.SURVEY_TABLES)])
    for vid in visits:
        sources = note_sources(by_visit.get(config.NOTE_TABLE, {}).get(vid), seen.get(config.NOTE_TABLE, set()))
        t = read_transcript(tfiles[vid])
        sources.append(transcript_source(t, codes=transcript_codes))
        seen["transcript"].update(c for c in t.columns if (t[c].astype(str).str.strip() != "").any())
        counts["transcript_rows"][vid] = len(t)

        vrow = by_visit.get("visit_occurrence.csv", {}).get(vid)
        lines = []
        for name in structured_tables:
            if name in config.JOINED_TABLES:
                rows = None
                if vrow is not None and len(vrow):
                    key = to_id(vrow[config.JOINED_TABLES[name]].iloc[0])
                    df = raw[name]
                    rows = df.loc[[key]] if key in df.index else None
            else:
                rows = by_visit.get(name, {}).get(vid)
            lines += table_lines(name, rows, seen[name])
        if lines:
            sources.append(Source("structured", "structured", "\n".join(lines)))
        for name in config.SURVEY_TABLES:
            rows = by_visit.get(name, {}).get(vid)
            if rows is not None and len(rows):
                survey = [ln for _, r in rows.iterrows() for ln in field_lines(r, list(rows.columns), seen[name])]
                if survey:
                    sources.append(Source(Path(name).stem, Path(name).stem, "\n".join(survey)))
        lab_rows = labs.get(vid)
        if lab_rows is not None and len(lab_rows):
            lab_lines = [" ".join(field_lines(r, lab_cols, seen[config.LABS_TABLE])) for _, r in lab_rows.iterrows()]
            sources.append(Source("labs", "labs", "\n".join(lab_lines)))
        counts["lab_rows"][vid] = 0 if lab_rows is None else len(lab_rows)
        for name, groups in by_visit.items():
            counts["rows"].setdefault(name, {})[vid] = len(groups.get(vid, []))
        docs[vid] = sources
    if drop_demographics:
        counts["dropped_columns"] = dropped

    return Corpus(visits=visits, docs=docs, fingerprint=fingerprint(tables_dir, transcripts_dir),
                  labeler_columns=labeler_columns, written_columns={k: sorted(v) for k, v in seen.items()},
                  counts=counts)


def column_check(corpus):
    """Section 2.1: every column the labeler sees, apart from the bare IDs, appears in the models' text for at least
    one visit. Returns {table: [missing columns]} (empty when parity holds). A column whose cells are all empty in
    these visits shows up here too; the caller reports it as such."""
    missing = {}
    for table, cols in corpus.labeler_columns.items():
        gap = [c for c in cols if written(c) and c not in corpus.written_columns.get(table, [])]
        if gap:
            missing[table] = gap
    return missing
