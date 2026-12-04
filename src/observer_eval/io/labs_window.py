"""Lab window (masterplan 2.1): a patient's labs ordered from 365 days before to 30 days after the visit date,
keeping the most recent result per test (procedure + component). Labs with no order date are dropped."""
from __future__ import annotations

import pandas as pd


def parse_dates(series: pd.Series) -> pd.Series:
    """Dates from text; times and time zones are dropped; unreadable -> NaT."""
    d = pd.to_datetime(series.astype(str).str.strip().replace("", None), errors="coerce", utc=True, format="mixed")
    return d.dt.tz_convert(None).dt.normalize()


def test_key(df: pd.DataFrame, cfg) -> pd.Series:
    lab = cfg.tables.labs
    proc = None
    for col in lab.test:
        if col in df.columns:
            proc = df[col].astype(str) if proc is None else proc.where(proc.str.strip() != "", df[col].astype(str))
    if proc is None:
        proc = pd.Series([""] * len(df), index=df.index)
    comp = df[lab.component].astype(str) if lab.component in df.columns else ""
    return proc.str.strip() + " | " + comp.str.strip()


def window_labs(labs: pd.DataFrame, visit_date, cfg) -> tuple[pd.DataFrame, int]:
    """(windowed rows of one patient's labs, number dropped for a missing order date)."""
    lab = cfg.tables.labs
    if labs is None or labs.empty:
        return labs.iloc[0:0] if labs is not None else pd.DataFrame(), 0
    vd = parse_dates(pd.Series([visit_date])).iloc[0]
    dates = parse_dates(labs[lab.order_date])
    no_date = int(dates.isna().sum())
    if pd.isna(vd):
        return labs.iloc[0:0], no_date
    keep = dates.notna() & (dates >= vd - pd.Timedelta(days=lab.days_before)) & \
        (dates <= vd + pd.Timedelta(days=lab.days_after))
    sub = labs[keep].copy()
    if sub.empty:
        return sub, no_date
    sub["_date"] = dates[keep]
    sub["_key"] = test_key(sub, cfg)
    sub["_row"] = range(len(sub))
    sub = sub.sort_values(["_date", "_row"]).groupby("_key", sort=False).tail(1)
    sub = sub.sort_values(["_date", "_key"])
    return sub.drop(columns=["_date", "_key", "_row"]), no_date
