"""Structured logging: one JSON object per line in logs/observer.log (rotated at 5 MB, 5 files kept).

What is logged, and why:
    request      every HTTP request: path, status, latency, request id -> spot errors and slow endpoints
    search       query, normalized query, system, result IDs, retrieval time -> reproduce a bad ranking
    chat_turn    action, query, filters, result IDs, citations checks, model fallbacks, per-stage timings and tokens
                 -> see whether a bad answer came from planning, retrieval, filters or the model
    startup      data fingerprint, system, model and its status -> know exactly what a run used
What is never logged: note text, passages or answers (they quote real notes). Logs hold visit IDs, which a reviewer
looks up in data/Tables. logs/ is excluded from git.

Read a log:   python -m core.logs            (summary: errors, fallbacks, slow turns)
              python -m core.logs --tail 20  (last 20 events, pretty-printed)
"""
import json
import logging
import logging.handlers
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = Path(os.getenv("OBSERVER_LOG_DIR", ROOT / "logs"))
_logger = None


def _get():
    global _logger
    if _logger is None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        _logger = logging.getLogger("observer")
        _logger.setLevel(logging.INFO)
        _logger.propagate = False
        h = logging.handlers.RotatingFileHandler(LOG_DIR / "observer.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(message)s"))
        _logger.addHandler(h)
    return _logger


def log(event, **fields):
    record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **fields}
    _get().info(json.dumps(record, default=str, ensure_ascii=False))


def _read(path):
    rows = []
    for p in sorted(path.parent.glob(path.name + "*"), reverse=True):
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def summarize(rows):
    reqs = [r for r in rows if r["event"] == "request"]
    turns = [r for r in rows if r["event"] == "chat_turn"]
    errors = [r for r in reqs if r.get("status", 200) >= 500]
    print(f"{len(reqs)} requests, {len(errors)} server errors, {len(turns)} chat turns")
    if turns:
        tot = sorted(t["timings"].get("total_ms", 0) for t in turns)
        print(f"chat turn latency: p50 {tot[len(tot) // 2]:.0f} ms, p95 {tot[int(len(tot) * 0.95) - 1 if len(tot) > 1 else 0]:.0f} ms")
        fb = [t for t in turns if t.get("fallback")]
        print(f"model fallbacks: {len(fb)}/{len(turns)}")
        for t in fb[-5:]:
            print(f"  turn {t['session']}#{t['turn']}: {t['fallback'][:120]}")
        for name in ("abstained",):
            print(f"{name}: {sum(bool(t.get(name)) for t in turns)}/{len(turns)}")
        acts = {}
        for t in turns:
            acts[t["action"]] = acts.get(t["action"], 0) + 1
        print("actions:", acts)
    for r in errors[-5:]:
        print(f"  error {r['status']} {r['path']} id={r.get('request_id')}")


if __name__ == "__main__":
    rows = _read(LOG_DIR / "observer.log")
    if "--tail" in sys.argv:
        n = int(sys.argv[sys.argv.index("--tail") + 1])
        for r in rows[-n:]:
            print(json.dumps(r, indent=1))
    else:
        summarize(rows)
