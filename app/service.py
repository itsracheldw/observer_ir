"""Observer IR inference service (FastAPI).

    uvicorn app.service:app --port 8000          # from the repo root
    open http://127.0.0.1:8000                   # chat page
    python app/cli.py chat                       # chat in the terminal
    python app/cli.py "patients on insulin"      # one-shot answer

Endpoints
    GET    /health            data, retrieval system, language model and whether it is reachable
    POST   /chat              {"message", "session_id"?} -> agent reply, results, checks; keeps the conversation
    DELETE /chat/{session_id} forget a conversation
    GET    /visit/{visit_id}?session_id=...   one visit in full (diagnoses, codes, medications, all note text,
                              redacted), only for visits already shown in that conversation
    POST   /search            {"query", "k"} -> ranked visits with context labels
    POST   /answer            {"query", "k"} -> extractive cited answer + the visits it used

Environment
    OBSERVER_SYSTEM          retrieval config from core.retrieval.SYSTEMS (default "observer_ltr", the learned
                             re-ranker in models/ltr.json, trained on this data with transcripts; if it is missing or
                             was trained on other data, the service answers 503 with the reason instead of switching)
    OBSERVER_TRANSCRIPTS     transcripts are required (data/Tables/transcripts/); "off" only for the notes-only comparison
    OBSERVER_LLM             agent model: "ollama:qwen2.5:7b" (default), "claude:haiku", "databricks:<endpoint>", or "none".
                             Models with tool calling drive the LangChain tool agent (core/lc_agent.py); others, or
                             OBSERVER_AGENT=rules, use the rule/JSON-plan agent (core/agent.py)
    OLLAMA_HOST              where Ollama runs (default http://127.0.0.1:11434)
    OBSERVER_ALLOWED_HOSTS   comma-separated Host names the service answers (default "127.0.0.1,localhost"). Requests
                             for any other host are refused, which blocks DNS-rebinding pages from reading records.
    OBSERVER_LOG_DIR         where logs/observer.log goes (default ./logs)
"""
import os
import sys
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException, Query as Param, Request  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from starlette.middleware.trustedhost import TrustedHostMiddleware  # noqa: E402

from core import generate, knowledge, tracing  # noqa: E402
from core.agent import Agent  # noqa: E402
from core.lc_agent import make_agent  # noqa: E402
from core.data import fingerprint, load_visits  # noqa: E402
from core.logs import log  # noqa: E402
from core.retrieval import SYSTEMS, Searcher  # noqa: E402

app = FastAPI(title="Observer IR", version="0.4-rc", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware,
                   allowed_hosts=[h.strip() for h in os.getenv("OBSERVER_ALLOWED_HOSTS", "127.0.0.1,localhost").split(",")])
STATE = {"visits": None, "searchers": {}, "system": os.getenv("OBSERVER_SYSTEM", "observer_ltr"), "agent": None,
         "sessions": OrderedDict()}
MAX_SESSIONS, SESSION_TTL_S = 200, 2 * 3600


@app.middleware("http")
async def access_log(request: Request, call_next):
    rid = uuid.uuid4().hex[:8]
    t = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as e:  # noqa: BLE001 - log, then let FastAPI return a plain 500
        log("request", request_id=rid, method=request.method, path=request.url.path, status=500,
            ms=round((time.perf_counter() - t) * 1000, 1), error=type(e).__name__)
        raise
    response.headers["X-Request-ID"] = rid
    log("request", request_id=rid, method=request.method, path=request.url.path, status=response.status_code,
        ms=round((time.perf_counter() - t) * 1000, 1))
    return response


class Query(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    source: str = Field("real", pattern="^real$")
    k: int = Field(5, ge=1, le=20)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    session_id: str | None = Field(None, pattern="^[0-9a-f]{32}$")


# One lock around building the data, index and agent: requests that arrive while the first build runs (the page,
# /health polling) wait for it instead of each starting their own build (with embeddings, dozens of parallel builds on
# one GPU took over 18 minutes on Colab). Reentrant, because agent() calls searcher() and visits().
BUILD = threading.RLock()


def visits():
    if STATE["visits"] is not None:
        return STATE["visits"]
    with BUILD:
        return _load_visits()


def _load_visits():
    if STATE["visits"] is None:
        try:
            STATE["visits"] = {v["doc_id"]: v for v in load_visits()}
        except ValueError as e:  # e.g. the transcripts are missing: say so instead of running without them
            log("startup_error", error=str(e)[:300])
            raise HTTPException(503, str(e))
    return STATE["visits"]


def searcher(source="real"):
    if source in STATE["searchers"]:
        return STATE["searchers"][source]
    with BUILD:
        return _build_searcher(source)


def _build_searcher(source):
    if source not in STATE["searchers"]:
        corpus = [v for v in visits().values() if v["source"] == source]
        if not corpus:
            raise HTTPException(404, f"no {source} visits in data/Tables")
        try:
            STATE["searchers"][source] = Searcher(corpus, SYSTEMS[STATE["system"]])
        except (ImportError, OSError, ValueError) as e:
            if SYSTEMS[STATE["system"]].get("ltr") or isinstance(e, ValueError):
                # the learned re-ranker is missing or was trained on other data: report it, never quietly swap systems
                log("startup_error", system=STATE["system"], error=str(e)[:300])
                raise HTTPException(503, f"{type(e).__name__}: {e}")
            log("fallback", what="retrieval", wanted=STATE["system"], used="observer_sparse", error=type(e).__name__)
            STATE["system"] = "observer_sparse"  # an embedding model that can't download: keyword search instead
            STATE["searchers"][source] = Searcher(corpus, SYSTEMS["observer_sparse"])
        log("startup", system=STATE["system"], visits=len(corpus), data=fingerprint())
    return STATE["searchers"][source]


def agent():
    if STATE["agent"] is not None:
        return STATE["agent"]
    with BUILD:
        return _build_agent()


def _build_agent():
    if STATE["agent"] is None:
        STATE["agent"] = make_agent(searcher(), visits(), os.getenv("OBSERVER_LLM"), log=log)
        log("startup", agent=type(STATE["agent"]).__name__, llm=STATE["agent"].llm.name, llm_status=STATE["agent"].llm_status)
    return STATE["agent"]


def browse_summary(v):
    """One visit for the browse list: the structured fields only (no note text), redacted like search results."""
    return {"doc_id": v["doc_id"], "visit_date": v["visit_date"], "sex": v["sex"], "age": v["age"],
            "diagnosis": generate.redact(v["diagnosis"])[:200], "icd_code": generate.redact(v.get("icd_code", ""))[:120],
            "medications": generate.redact(v.get("medications", "")), "has_transcript": bool(v.get("has_transcript")),
            "has_note": bool(v.get("has_note")), "affect": v.get("affect", ""), "proficiency": v.get("proficiency", ""),
            "conditions": [[generate.redact(name), code] for name, code in v.get("conditions", [])]}


def visit_summary(r):
    v = visits()[r["doc_id"]]
    body = r["chunk"].split("\n", 1)[-1]
    return {"doc_id": r["doc_id"], "score": round(r["score"], 4), "visit_date": v["visit_date"], "sex": v["sex"],
            "age": v["age"], "diagnosis": v["diagnosis"][:200], "context": r["context"], "snippet": generate.redact(body[:300]),
            # for the result cards: codes, medications and transcript labels (structured fields, redacted like the rest)
            "icd_code": generate.redact(v.get("icd_code", ""))[:120], "medications": generate.redact(v.get("medications", ""))[:200],
            "has_transcript": bool(v.get("has_transcript")), "affect": v.get("affect", ""), "proficiency": v.get("proficiency", ""),
            "tag": r.get("tag")}  # research mode: the model's label of how the visit mentions the concept


def session_for(sid):
    now = time.time()
    for key in [k for k, s in STATE["sessions"].items() if now - s["created"] > SESSION_TTL_S]:
        del STATE["sessions"][key]
    if sid and sid in STATE["sessions"]:
        STATE["sessions"].move_to_end(sid)
        return STATE["sessions"][sid]
    s = Agent.new_session()  # unknown or expired IDs start a new conversation; they never reveal another one
    STATE["sessions"][s["id"]] = s
    while len(STATE["sessions"]) > MAX_SESSIONS:
        STATE["sessions"].popitem(last=False)
    return s


@app.get("/health")
def health():
    a = agent()
    return {"status": "ok", "system": STATE["system"], "visits": {"real": len(visits())}, "llm": a.llm.name,
            "llm_status": a.llm_status, "agent": "tools" if type(a).__name__ == "ToolAgent" else "rules", "data": fingerprint(),
            "tracing": tracing.status(), "knowledge": knowledge.status()}


def _rule_agent():
    if STATE.get("rule_agent") is None:
        from core.agent import Agent
        STATE["rule_agent"] = Agent(searcher(), visits(), llm="none", log=log)
    return STATE["rule_agent"]


@app.post("/chat")
def chat(c: ChatIn):
    session = session_for(c.session_id)
    try:
        out = agent().turn(session, c.message)
        return reply(session, out)
    except Exception as e:  # noqa: BLE001 - never leave the page with a bare 500: show the error, answer with rules
        traceback.print_exc()
        err = f"{type(e).__name__}: {str(e)[:300]}"
        log("chat_error", session=session["id"][:8], error=err)
        try:
            out = _rule_agent().turn(session, c.message)
        except Exception as e2:  # noqa: BLE001
            traceback.print_exc()
            return JSONResponse(status_code=500, content={"detail": f"{err}; rule agent also failed: {type(e2).__name__}: {e2}"})
        out["fallback"] = "; ".join(x for x in (out.get("fallback"), f"agent error ({err}); answered with the rule agent") if x)
        return reply(session, out)


def reply(session, out):
    """The /chat response. Remembers which visits this conversation has shown, for /visit."""
    session.setdefault("shown", set()).update(r["doc_id"] for r in out["results"])
    return {**out, "system": STATE["system"], "results": [visit_summary(r) for r in out["results"]]}


@app.delete("/chat/{session_id}")
def forget(session_id: str):
    STATE["sessions"].pop(session_id, None)
    return {"status": "forgotten"}


@app.get("/visits")
def browse(offset: int = Param(0, ge=0), limit: int = Param(50, ge=1, le=500),
           session_id: str | None = Param(None, pattern="^[0-9a-f]{32}$")):
    """Every searchable visit, newest first, one page at a time, so a researcher can scroll before searching. The
    listed visits count as shown in this conversation, so "Full visit" opens them like search results. The session
    it returns (new when none is given) is the one the page then uses for /chat."""
    session = session_for(session_id)
    ids = sorted(visits(), key=lambda vid: (visits()[vid]["visit_date"], vid), reverse=True)
    page = ids[offset: offset + limit]
    session.setdefault("shown", set()).update(page)
    log("browse", session=session["id"][:8], offset=offset, n=len(page))
    return {"session_id": session["id"], "total": len(ids), "offset": offset,
            "results": [browse_summary(visits()[vid]) for vid in page]}


@app.get("/catalog")
def catalog():
    """Every coded diagnosis in the data (visits and patients with it) and the medications ordered, so researchers can
    see which conditions the dataset covers. Structured fields only, no note text."""
    from core import analysis
    return analysis.catalog(visits())


@app.get("/visit/{visit_id}")
def visit(visit_id: str, session_id: str = Param(pattern="^[0-9a-f]{32}$")):
    """One visit in full, redacted. Only visits this conversation has already shown, so the page can't be used to
    page through every record; unknown visits and unknown sessions get the same 404."""
    s = STATE["sessions"].get(session_id)
    vid = visit_id.strip().upper()
    if not s or vid not in s.get("shown", ()) or vid not in visits():
        raise HTTPException(404, "visit not shown in this conversation")
    v = visits()[vid]
    log("visit_view", session=session_id[:8], visit=vid)
    return {"doc_id": vid, "visit_date": v["visit_date"], "sex": v["sex"], "age": v["age"],
            "diagnosis": generate.redact(v["diagnosis"]), "icd_code": v["icd_code"],
            "medications": generate.redact(v["medications"]), "words": len(v["text"].split()),
            "text": generate.redact(v["text"])}


@app.post("/search")
def search(q: Query):
    s = searcher(q.source)
    t = time.perf_counter()
    results = s.search(q.query, k=q.k)
    ms = round((time.perf_counter() - t) * 1000, 1)
    log("search", query=q.query, system=STATE["system"], ids=[r["doc_id"] for r in results], retrieval_ms=ms)
    return {"query": q.query, "source": q.source, "system": STATE["system"], "retrieval_ms": ms,
            "results": [visit_summary(r) for r in results]}


@app.post("/answer")
def answer(q: Query):
    s = searcher(q.source)
    t = time.perf_counter()
    results = s.search(q.query, k=max(q.k, generate.TOP_PASSAGES))
    retrieval_ms = round((time.perf_counter() - t) * 1000, 1)
    out = generate.answer(q.query, results, visits())
    log("search", endpoint="answer", query=q.query, system=STATE["system"], ids=[r["doc_id"] for r in results[:q.k]],
        retrieval_ms=retrieval_ms, abstained=out["checks"]["abstained"], pii_flags=out["checks"]["pii_flags"])
    return {"query": q.query, "source": q.source, "system": STATE["system"], "retrieval_ms": retrieval_ms, **out,
            "results": [visit_summary(r) for r in results[: q.k]]}


@app.get("/observer-logo.png", include_in_schema=False)
def logo():
    """The Observer logo for the page's top bar (the only file served besides the page)."""
    return FileResponse(Path(__file__).parent / "observer-logo.png", media_type="image/png")


@app.get("/", response_class=HTMLResponse)
def page():
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
