"""The search app's web service (FastAPI). Start it with `make app` (or `python scripts/run_app.py`), then open
http://127.0.0.1:8000.

Endpoints
    GET    /                       the search page
    GET    /health                 corpus size, offered models, the default model and why, device
    POST   /search                 {"query", "model"?} -> every visit ranked, best first, with its best passage
    POST   /followup               {"query", "previous", "mode": narrow|combine, "within_top"?, "visits"?}
    POST   /analyze                {"visits"} -> counts for charts (diagnoses, medications, labs, months, ...)
    GET    /visit/{visit_id}       one visit's sources, as the models read them
    GET    /cohorts                saved cohorts (name, visit IDs, query, model)
    POST   /cohorts                {"name", "visits", "query"?, "model"?}
    PATCH  /cohorts/{id}           {"name"?, "visits"?, "add"?, "remove"?}
    DELETE /cohorts/{id}
    GET    /cohorts/{id}/export    the cohort's visit IDs as CSV

The service answers only the host names in config app.allowed_hosts (default 127.0.0.1 and localhost), so a web
page elsewhere can't read records through it (DNS rebinding). It shows record text: run it only on approved
storage, for people approved to see the data.
"""
from __future__ import annotations

import io
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from observer_eval.app.engine import AppError, Engine

STATIC = Path(__file__).resolve().parent / "static"


class SearchIn(BaseModel):
    query: str = Field(max_length=2000)
    model: str | None = Field(None, max_length=10)


class FollowUpIn(BaseModel):
    query: str = Field(max_length=2000)
    previous: str = Field(max_length=2000)
    model: str | None = Field(None, max_length=10)
    mode: str = Field("narrow", pattern="^(narrow|combine)$")
    within_top: int = Field(20, ge=1, le=1000)
    visits: list[int] | None = Field(None, max_length=1000)


class AnalyzeIn(BaseModel):
    visits: list[int] = Field(max_length=2000)


class CohortIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    visits: list[int] = Field(default_factory=list, max_length=1000)
    query: str = Field("", max_length=2000)
    model: str = Field("", max_length=10)


class CohortPatch(BaseModel):
    name: str | None = Field(None, max_length=200)
    visits: list[int] | None = Field(None, max_length=1000)
    add: list[int] | None = Field(None, max_length=1000)
    remove: list[int] | None = Field(None, max_length=1000)


def create_app(cfg, engine: Engine | None = None) -> FastAPI:
    eng = engine or Engine(cfg)
    app = FastAPI(title="Clinic-visit search", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(cfg.app.get("allowed_hosts", ["127.0.0.1",
                                                                                                 "localhost"])))
    app.state.engine = eng

    def bad(e: Exception):
        raise HTTPException(400, str(e))

    @app.get("/", response_class=HTMLResponse)
    def page():
        return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"),
                            headers={"Cache-Control": "no-store"})

    @app.get("/health")
    def health():
        return eng.health()

    @app.post("/search")
    def search(body: SearchIn):
        try:
            return eng.search(body.query, body.model)
        except AppError as e:
            bad(e)

    @app.post("/followup")
    def followup(body: FollowUpIn):
        try:
            return eng.follow_up(body.query, body.previous, body.model, body.mode, body.within_top, body.visits)
        except AppError as e:
            bad(e)

    @app.post("/analyze")
    def analyze(body: AnalyzeIn):
        try:
            return eng.analyze(body.visits)
        except AppError as e:
            bad(e)

    @app.get("/visit/{visit_id}")
    def visit(visit_id: int):
        try:
            return eng.visit(visit_id)
        except KeyError:
            raise HTTPException(404, f"visit {visit_id} is not in the corpus") from None

    @app.get("/cohorts")
    def cohorts():
        try:
            return eng.cohorts.list()
        except AppError as e:
            bad(e)

    @app.post("/cohorts")
    def create(body: CohortIn):
        try:
            return eng.cohorts.create(body.name, body.visits, body.query, body.model)
        except AppError as e:
            bad(e)

    @app.patch("/cohorts/{cid}")
    def update(cid: str, body: CohortPatch):
        try:
            return eng.cohorts.update(cid, body.name, body.visits, body.add, body.remove)
        except KeyError:
            raise HTTPException(404, "no such cohort") from None
        except AppError as e:
            bad(e)

    @app.delete("/cohorts/{cid}")
    def delete(cid: str):
        try:
            eng.cohorts.delete(cid)
        except KeyError:
            raise HTTPException(404, "no such cohort") from None
        return {"deleted": cid}

    @app.get("/cohorts/{cid}/export")
    def export(cid: str):
        try:
            c = eng.cohorts.get(cid)
        except KeyError:
            raise HTTPException(404, "no such cohort") from None
        buf = io.StringIO()
        buf.write("visit_id\n")
        for v in c["visits"]:
            buf.write(f"{v}\n")
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in c["name"])[:60] or "cohort"
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{safe}.csv"'})

    return app
