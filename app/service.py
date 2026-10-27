"""Observer IR inference service (FastAPI).

    uvicorn app.service:app --port 8000          # from the repo root
    open http://127.0.0.1:8000                   # web page
    python app/cli.py "patients who denied chest pain"   # command line, calls this service

Endpoints
    GET  /health   which system is loaded and how many visits each source has
    POST /search   {"query", "k"}                                       -> ranked visits with context labels
    POST /answer   {"query", "source", "k", "mode": "llm"|"extractive"}    -> cited answer + the visits it used

Environment
    OBSERVER_SYSTEM          retrieval config from core.retrieval.SYSTEMS (default "observer"; falls back to
                             "observer_sparse" if MiniLM can't be loaded)
    ANTHROPIC_API_KEY        enables mode="llm" (Claude); without it answers are extractive
    OBSERVER_ALLOW_REAL_API  set to 1 only with lab approval to send real records to the API
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from core import generate  # noqa: E402
from core.data import load_visits  # noqa: E402
from core.retrieval import SYSTEMS, Searcher  # noqa: E402

app = FastAPI(title="Observer IR", version="0.3-alpha")
STATE = {"visits": None, "searchers": {}, "system": os.getenv("OBSERVER_SYSTEM", "observer")}


class Query(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    source: str = Field("real", pattern="^real$")
    k: int = Field(5, ge=1, le=20)
    mode: str = Field("llm", pattern="^(llm|extractive)$")


def searcher(source):
    if STATE["visits"] is None:
        STATE["visits"] = {v["doc_id"]: v for v in load_visits()}
    if source not in STATE["searchers"]:
        corpus = [v for v in STATE["visits"].values() if v["source"] == source]
        if not corpus:
            raise HTTPException(404, f"no {source} visits in data/Tables")
        try:
            STATE["searchers"][source] = Searcher(corpus, SYSTEMS[STATE["system"]])
        except (ImportError, OSError) as e:  # MiniLM missing or can't download
            print(f"[observer] {STATE['system']} unavailable ({e.__class__.__name__}); using observer_sparse")
            STATE["system"] = "observer_sparse"
            STATE["searchers"][source] = Searcher(corpus, SYSTEMS["observer_sparse"])
    return STATE["searchers"][source]


def visit_summary(r):
    v = STATE["visits"][r["doc_id"]]
    body = r["chunk"].split("\n", 1)[-1]
    return {"doc_id": r["doc_id"], "score": round(r["score"], 4), "visit_date": v["visit_date"],
            "diagnosis": v["diagnosis"][:200], "context": r["context"], "snippet": body[:300]}


@app.get("/health")
def health():
    if STATE["visits"] is None:
        STATE["visits"] = {v["doc_id"]: v for v in load_visits()}
    counts = {"real": sum(v["source"] == "real" for v in STATE["visits"].values())}
    return {"status": "ok", "system": STATE["system"], "visits": counts, "llm_enabled": bool(os.getenv("ANTHROPIC_API_KEY")),
            "real_data_api_allowed": os.getenv("OBSERVER_ALLOW_REAL_API") == "1", "model": generate.MODEL}


@app.post("/search")
def search(q: Query):
    s = searcher(q.source)
    t = time.perf_counter()
    results = s.search(q.query, k=q.k)
    return {"query": q.query, "source": q.source, "system": STATE["system"],
            "retrieval_ms": round((time.perf_counter() - t) * 1000, 1), "results": [visit_summary(r) for r in results]}


@app.post("/answer")
def answer(q: Query):
    s = searcher(q.source)
    t = time.perf_counter()
    results = s.search(q.query, k=max(q.k, generate.TOP_PASSAGES))
    retrieval_ms = round((time.perf_counter() - t) * 1000, 1)
    out = generate.answer(q.query, results, STATE["visits"], mode=q.mode)
    return {"query": q.query, "source": q.source, "system": STATE["system"], "retrieval_ms": retrieval_ms, **out,
            "results": [visit_summary(r) for r in results[: q.k]]}


@app.get("/", response_class=HTMLResponse)
def page():
    return (Path(__file__).parent / "index.html").read_text()
