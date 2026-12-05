"""Read the OMOP-style tables (one CSV per table). Every value is read as text, exactly as written.
Errors name files and columns only."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from observer_eval.infra.guards import InputError


def read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[], encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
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
