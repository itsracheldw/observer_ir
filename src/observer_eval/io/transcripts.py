"""Read one transcript per visit: data/Transcripts/<visit_occurrence_id>.csv (or .xlsx).
Rows are put in time order by their Timestamp ([MM:SS] or [HH:MM:SS]); counts only are reported."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from observer_eval.infra.guards import InputError
from observer_eval.io.tables import read_csv, require_columns

_TS = re.compile(r"^\s*\[?\s*(?:(\d+):)?(\d{1,2}):(\d{2}(?:\.\d+)?)\s*\]?\s*$")


def parse_timestamp(ts: str):
    """Seconds from '[MM:SS]', '[HH:MM:SS]' (brackets optional); None if it can't be read."""
    m = _TS.match(str(ts))
    if not m:
        return None
    h, mnt, s = m.groups()
    return (int(h) * 3600 if h else 0) + int(mnt) * 60 + float(s)


@dataclass
class TranscriptReport:
    files: int = 0
    non_numeric_names: list = field(default_factory=list)
    duplicates: list = field(default_factory=list)
    unparseable_timestamps: int = 0
    reordered_files: int = 0
    read_as: dict = field(default_factory=dict)   # e.g. {"xlsx": 3}: ".csv" files that were Excel


def _read(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        df = pd.read_excel(path, dtype=str).fillna("")
        df.columns = [str(c).strip() for c in df.columns]
        return df
    return read_csv(path)


def load_transcripts(cfg) -> tuple[dict[int, pd.DataFrame], TranscriptReport]:
    tdir = Path(cfg.paths.transcripts_dir)
    if not tdir.is_dir():
        raise InputError(f"transcripts folder not found: {tdir}")
    rep = TranscriptReport()
    out: dict[int, pd.DataFrame] = {}
    files = sorted([p for p in tdir.iterdir() if p.suffix.lower() in (".csv", ".xlsx")
                    and not p.name.startswith(("~$", "."))])
    for p in files:
        rep.files += 1
        if not p.stem.strip().isdigit():
            rep.non_numeric_names.append(p.name)
            continue
        vid = int(p.stem)
        if vid in out:
            rep.duplicates.append(vid)
            if p.suffix.lower() != ".csv":
                continue
        df = _read(p)
        rep.read_as[df.attrs.get("read_as", "xlsx")] = rep.read_as.get(df.attrs.get("read_as", "xlsx"), 0) + 1
        require_columns(df, f"transcript {p.name}", cfg.transcript.columns)
        secs = [parse_timestamp(t) for t in df["Timestamp"]]
        bad = sum(s is None for s in secs)
        rep.unparseable_timestamps += bad
        if bad == 0 and len(df):
            order = sorted(range(len(df)), key=lambda i: (secs[i], i))
            if order != list(range(len(df))):
                rep.reordered_files += 1
                df = df.iloc[order].reset_index(drop=True)
        out[vid] = df
    return out, rep
