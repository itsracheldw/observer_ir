"""Timing (masterplan 4.5): one-time setup per model and per-query wall-clock time to rank all 104 visits with
the models loaded; median and 95th percentile."""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0


def write_timing(path: Path, model: str, setup_seconds: float, per_query: dict, device: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "query_id", "seconds", "setup_seconds", "device"])
        for q, s in per_query.items():
            w.writerow([model, q, f"{s:.6f}", f"{setup_seconds:.3f}", device])


def summarize(per_query_seconds) -> dict:
    a = np.asarray(list(per_query_seconds), dtype=float)
    if a.size == 0:
        return {"median_ms": None, "p95_ms": None, "n": 0}
    return {"median_ms": float(np.median(a) * 1000), "p95_ms": float(np.percentile(a, 95) * 1000), "n": int(a.size)}
