"""Read the OMOP-style tables (one CSV per table). Every value is read as text, exactly as written.
Errors name files and columns only."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from observer_eval.infra.guards import InputError


def read_csv(path: Path) -> pd.DataFrame:
    """A CSV as text. Two kinds of export file are handled the way the labeling notebook handles them:
    a ".csv" that is really an Excel workbook (it starts with the zip signature "PK") is read as Excel, and a file
    that isn't UTF-8 is read as Windows-1252. df.attrs["read_as"] says which ("csv", "xlsx" or "cp1252")."""
    path = Path(path)
    with open(path, "rb") as fh:
        head = fh.read(4)
    if head.startswith(b"PK"):
        df = pd.read_excel(path, dtype=str).fillna("")
        read_as = "xlsx"
    else:
        try:
            df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[], encoding="utf-8-sig")
            read_as = "csv"
        except UnicodeDecodeError:
            try:
                df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[], encoding="cp1252")
                read_as = "cp1252"
            except (UnicodeDecodeError, ValueError) as e:
                raise InputError(f"{path.name}: neither UTF-8 nor Windows-1252 text, and not an Excel file") from e
    df.columns = [str(c).strip() for c in df.columns]
    df.attrs["read_as"] = read_as
    return df


def require_columns(df: pd.DataFrame, table: str, cols) -> None:
    missing = sorted(set(cols) - set(df.columns))
    if missing:
        raise InputError(f"table {table}: missing columns {missing}")


def load_tables(cfg) -> dict[str, pd.DataFrame]:
    """{table: DataFrame} for every used table. A missing used table stops with its name; the excluded tables
    are never read."""
    tdir = Path(cfg.paths.tables_dir)
    if not tdir.is_dir():
        raise InputError(f"tables folder not found: {tdir}")
    missing = [t for t in cfg.tables.used if not (tdir / f"{t}.csv").exists()]
    if missing:
        raise InputError(f"tables missing from {tdir}: {missing}")
    tables = {t: read_csv(tdir / f"{t}.csv") for t in cfg.tables.used}
    for t, cols in cfg.tables.required_columns.items():
        if t in tables:
            require_columns(tables[t], t, cols)
    for t in cfg.tables.per_visit_tables:
        require_columns(tables[t], t, [cfg.tables.visit_fk])
    return tables


def extra_files(cfg) -> list[str]:
    """CSV files in the tables folder that the study does not use (names only)."""
    tdir = Path(cfg.paths.tables_dir)
    known = set(cfg.tables.used) | set(cfg.tables.excluded)
    return sorted(p.stem for p in tdir.glob("*.csv") if p.stem not in known)
