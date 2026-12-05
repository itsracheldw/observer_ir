"""The search app's engine: ranks all visits for a researcher's query with one of the study's models, using the
same visit text, passages, query cleanup, tie order and scoring code as the evaluation (runner.Pipeline), so what
the app shows is what the study measured.

    eng = Engine(cfg)
    eng.search("patients who deny chest pain", model="S4")   # every visit, best first, with its best passage
    eng.visit(7)                                              # one visit's sources, as the models read them
    eng.cohorts.create("Chest pain", [3, 7], query=..., model=...)

The default model is config app.default_model (S4) until `make results` names a recommended model from a real
(not fixture) run; then that one, if the app offers it. Nothing here writes record text anywhere: cohorts hold
visit IDs, the query and the model name only.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

from observer_eval.infra.cache import atomic_write_json
from observer_eval.infra.guards import InputTooLong
from observer_eval.retrieval.common import clean_query

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)")


class AppError(Exception):
    """A problem the user can fix (shown as a 400 with this message)."""


def redact(text: str) -> str:
    """Belt and braces on de-identified data: e-mail addresses and phone numbers are masked before display."""
    return _PHONE.sub("[phone]", _EMAIL.sub("[email]", str(text)))


def choose_default(cfg, results_root: Path) -> tuple[str, str]:
    """(model, why). The recommendation from a real run's deck_inputs.json, else config app.default_model."""
    app = cfg.app
    offered = list(app.models)
    fallback = app.default_model if app.default_model in offered else offered[0]
    if not app.get("use_recommendation", True):
        return fallback, "config app.default_model (use_recommendation is off)"
    p = Path(results_root) / "deck" / "deck_inputs.json"
    if not p.exists():
        return fallback, "config app.default_model (no results yet: run make results after the model runs)"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return fallback, "config app.default_model (deck_inputs.json could not be read)"
    if d.get("fake_models"):
        return fallback, "config app.default_model (the results on disk are a fixture run, not real results)"
    rec = ((d.get("slide23_quality_vs_cost") or {}).get("recommendation") or {}).get("recommended_fastest_of_leaders")
    if rec in offered:
        return rec, f"recommended by the study's results (commit {str(d.get('git_commit', ''))[:7]})"
    if rec:
        return fallback, f"config app.default_model (the recommended model {rec} is not offered in the app)"
    return fallback, "config app.default_model (the results name no recommendation)"


class CohortStore:
    """Saved cohorts in one JSON file: name, visit IDs, the query and model that found them, timestamps."""

    def __init__(self, path: Path, valid_visits):
        self.path = Path(path)
        self.valid = set(valid_visits)
        self._lock = threading.Lock()

    def _read(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except ValueError:
            raise AppError(f"cohort file {self.path.name} is not valid JSON; fix or remove it") from None

    def _clean(self, name, visits) -> tuple[str, list[int]]:
        name = " ".join(str(name or "").split())[:120]
        if not name:
            raise AppError("a cohort needs a name")
        out = []
        for v in visits or []:
            try:
                v = int(v)
            except (TypeError, ValueError):
                raise AppError(f"visit ID {v!r} is not a number") from None
            if v not in self.valid:
                raise AppError(f"visit {v} is not in the corpus")
            if v not in out:
                out.append(v)
        return name, out

    def list(self) -> list[dict]:
        with self._lock:
            d = self._read()
        return sorted(({"id": k, **v} for k, v in d.items()), key=lambda c: c.get("updated", ""), reverse=True)

    def get(self, cid: str) -> dict:
        with self._lock:
            d = self._read()
        if cid not in d:
            raise KeyError(cid)
        return {"id": cid, **d[cid]}

    def create(self, name, visits, query="", model="") -> dict:
        name, visits = self._clean(name, visits)
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            d = self._read()
            cid = uuid.uuid4().hex[:12]
            d[cid] = {"name": name, "visits": visits, "query": str(query or "")[:500], "model": str(model or ""),
                      "created": stamp, "updated": stamp}
            atomic_write_json(self.path, d)
        return {"id": cid, **d[cid]}

    def update(self, cid, name=None, visits=None, add=None, remove=None) -> dict:
        with self._lock:
            d = self._read()
            if cid not in d:
                raise KeyError(cid)
            c = d[cid]
            new_visits = list(c["visits"]) if visits is None else visits
            new_visits = new_visits + [v for v in (add or []) if v not in new_visits]
            drop = {int(v) for v in (remove or []) if str(v).lstrip("-").isdigit()}
            new_visits = [v for v in new_visits if int(v) not in drop]
            c["name"], c["visits"] = self._clean(c["name"] if name is None else name, new_visits)
            c["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            atomic_write_json(self.path, d)
        return {"id": cid, **c}

    def delete(self, cid) -> None:
        with self._lock:
            d = self._read()
            if cid not in d:
                raise KeyError(cid)
            del d[cid]
            atomic_write_json(self.path, d)


class Engine:
    def __init__(self, cfg, log=print, pipeline=None):
        from observer_eval.runner import Pipeline
        self.cfg = cfg
        self.app = cfg.app
        self.log = log
        self.pipe = pipeline or Pipeline(cfg, run_tag="app", cache_tag=self.app.get("embedding_cache_tag"),
                                         track_best=True, log=log)
        unknown = [m for m in self.app.models if m not in ("S1", "S2", "S3", "S4", "S5a", "S5b")]
        if unknown:
            raise ValueError(f"config app.models has unknown models: {unknown}")
        self.models = list(self.app.models)
        self.default_model, self.default_reason = choose_default(cfg, Path(cfg.paths.results_root))
        self.cohorts = CohortStore(Path(cfg.paths.results_root) / "app" / "cohorts.json", self.pipe.visits)
        self._lock = threading.Lock()
        self._cache: OrderedDict = OrderedDict()
        self._summaries: dict[int, dict] = {}
        self._passage_by_visit: dict[int, list[int]] = {}
        for i, p in enumerate(self.pipe.passages):
            self._passage_by_visit.setdefault(p.visit, []).append(i)
        log(f"[app] {len(self.pipe.visits)} visits, {len(self.pipe.passages)} passages; models {self.models}; "
            f"default {self.default_model}: {self.default_reason}")

    # ---------------------------------------------------------------- info

    def health(self) -> dict:
        return {"ok": True, "visits": len(self.pipe.visits), "passages": len(self.pipe.passages),
                "models": self.models, "default_model": self.default_model, "default_reason": self.default_reason,
                "device": self.pipe.device_label, "fake_models": bool(self.cfg.models.fake),
                "passages_key": self.pipe.key, "page_size": int(self.app.get("page_size", 20))}

    def summary(self, vid: int) -> dict:
        """Structured facts for a result card: date, diagnoses (official names), how many notes, survey or labs."""
        if vid not in self._summaries:
            b = self.pipe.builder
            row = b.visit_rows[vid]
            tables = b.visit_tables(vid)
            dx = []
            cond = tables.get("condition_occurrence")
            if cond is not None:
                raw = cond.attrs.get("raw_columns", list(cond.columns))
                col = next((shown for shown, r in zip(cond.columns, raw) if r == "condition_concept_name"), None)
                if col is not None:
                    dx = [redact(x) for x in dict.fromkeys(str(v).strip() for v in cond[col]) if x]
            doc = self.pipe.docs.get(vid)
            kinds = [s.kind for s in doc.sources] if doc else []
            self._summaries[vid] = {
                "visit_id": vid, "visit_date": str(row.get(self.cfg.tables.visit_date, "")).strip(),
                "diagnoses": dx[:6], "n_diagnoses": len(dx), "n_notes": kinds.count("note"),
                "has_transcript": "transcript" in kinds,
                "has_survey": any(k.startswith("survey") for k in kinds), "has_labs": "lab" in kinds}
        return self._summaries[vid]

    # ---------------------------------------------------------------- search

    @staticmethod
    def query_id(cleaned: str) -> str:
        """The ID a query gets in the app: it seeds the shared random tie order (masterplan 3.1), so the same query
        always gets the same order of tied visits."""
        return "app-" + hashlib.sha256(cleaned.encode()).hexdigest()[:16]

    def search(self, query: str, model: str | None = None) -> dict:
        model = model or self.default_model
        if model not in self.models:
            raise AppError(f"model {model} is not offered; choose one of {self.models}")
        raw = str(query or "")
        if len(raw) > int(self.app.get("max_query_chars", 500)):
            raise AppError(f"the query is longer than {self.app.get('max_query_chars', 500)} characters")
        q = clean_query(raw)
        if not q:
            raise AppError("type a query: it is empty after removing invisible characters")
        key = (model, q)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            qid = self.query_id(q)
            t0 = time.perf_counter()
            try:
                res, _, skipped = self.pipe.rank_queries([model], [(qid, raw, "")], progress_every=0)
            except InputTooLong as e:
                raise AppError(f"the query is too long for {model}'s input limit ({e}); shorten it") from None
            if qid not in res[model]:
                raise AppError(f"{model} could not rank this query: {skipped[model].get(qid, 'unknown reason')}")
            order, scores = res[model][qid]
            best = self.pipe.best.get(model, {}).get(qid, {})
            secs = time.perf_counter() - t0
            results = []
            for r, v in enumerate(order, 1):
                s = scores.get(v)
                item = {"rank": r, "score": None if s is None or s != s or s in (float("inf"), float("-inf"))
                        else round(float(s), 6), **self.summary(v)}
                pi = best.get(v)
                if pi is not None:
                    p = self.pipe.passages[pi]
                    item["snippet"] = redact(p.text[:600])
                    item["snippet_source"] = p.source
                results.append(item)
            out = {"query": raw, "cleaned_query": q, "model": model, "seconds": round(secs, 3),
                   "n_visits": len(results), "results": results}
            self._cache[key] = out
            while len(self._cache) > 64:
                self._cache.popitem(last=False)
            return out

    # ---------------------------------------------------------------- one visit

    def visit(self, vid: int) -> dict:
        if vid not in self.pipe.builder.visit_rows:
            raise KeyError(vid)
        doc = self.pipe.docs.get(vid)
        sources = []
        for s in doc.sources if doc else []:
            text = "\n".join(str(x) for x in s.lines)
            sources.append({"kind": s.kind, "name": s.name, "text": redact(text)})
        return {**self.summary(vid), "sources": sources,
                "n_passages": len(self._passage_by_visit.get(vid, []))}

    # ---------------------------------------------------------------- follow-ups

    def follow_up(self, query: str, previous: str, model: str | None = None, mode: str = "narrow",
                  within_top: int = 20, visits: list | None = None) -> dict:
        """A follow-up question on earlier results, answered with the same model and code (no language model):
        narrow  - rank the new question among the previous question's top `within_top` visits (or `visits`);
        combine - rank every visit by both questions together (reciprocal rank fusion, k = config rrf_k)."""
        if mode not in ("narrow", "combine"):
            raise AppError("mode must be 'narrow' or 'combine'")
        new = self.search(query, model)
        if not str(previous or "").strip():
            raise AppError("a follow-up needs the earlier question")
        prev = self.search(previous, new["model"])
        prev_rank = {r["visit_id"]: r["rank"] for r in prev["results"]}
        new_rank = {r["visit_id"]: r["rank"] for r in new["results"]}
        by_id = {r["visit_id"]: r for r in new["results"]}
        if mode == "narrow":
            if visits:
                keep = {int(v) for v in visits if int(v) in by_id}
                scope = f"the {len(keep)} visits given"
            else:
                n = max(1, min(int(within_top), len(prev["results"])))
                keep = {r["visit_id"] for r in prev["results"][:n]}
                scope = f"the top {n} visits for “{prev['query']}”"
            order = [r["visit_id"] for r in new["results"] if r["visit_id"] in keep]
        else:
            k = float(self.cfg.rrf_k)
            fused = {v: 1 / (k + prev_rank[v]) + 1 / (k + new_rank[v]) for v in new_rank}
            order = sorted(fused, key=lambda v: (-fused[v], new_rank[v]))
            scope = f"all visits, ranked by both “{prev['query']}” and “{new['query']}”"
        results = []
        for i, v in enumerate(order, 1):
            item = dict(by_id[v])
            item.update(rank=i, rank_new_question=new_rank[v], rank_previous_question=prev_rank[v])
            results.append(item)
        return {**new, "results": results, "n_visits": len(results), "mode": mode, "scope": scope,
                "previous_query": prev["query"]}

    # ---------------------------------------------------------------- analysis of a set of visits

    def analyze(self, visits: list) -> dict:
        """Counts over a set of visits (e.g. the top results or a cohort), for charts: diagnoses, medications,
        lab tests, visit months, sources, vitals and survey answers. Counts of visits, never record text."""
        from collections import Counter

        import pandas as pd
        ids = []
        for v in visits or []:
            try:
                v = int(v)
            except (TypeError, ValueError):
                raise AppError(f"visit ID {v!r} is not a number") from None
            if v not in self.pipe.builder.visit_rows:
                raise AppError(f"visit {v} is not in the corpus")
            if v not in ids:
                ids.append(v)
        if not ids:
            raise AppError("choose at least one visit to analyze")
        b = self.pipe.builder
        dx, meds, labs, months, sources = Counter(), Counter(), Counter(), Counter(), Counter()
        vitals: dict[str, list] = {}
        survey: dict[str, Counter] = {}

        def col(df, raw_name):
            raw = df.attrs.get("raw_columns", list(df.columns))
            return next((shown for shown, r in zip(df.columns, raw) if r == raw_name), None)

        for v in ids:
            t = b.visit_tables(v)
            s = self.summary(v)
            sources.update([k for k, on in (("clinic note", s["n_notes"] > 0), ("no clinic note", s["n_notes"] == 0),
                                            ("transcript", s["has_transcript"]), ("survey", s["has_survey"]),
                                            ("labs", s["has_labs"])) if on])
            if s["visit_date"]:
                months[s["visit_date"][:7]] += 1
            c = t.get("condition_occurrence")
            if c is not None and col(c, "condition_concept_name"):
                dx.update({redact(x) for x in c[col(c, "condition_concept_name")].astype(str).str.strip() if x})
            d = t.get("drug_exposure")
            if d is not None:
                name = col(d, "drug_concept_name") or col(d, "description")
                if name:
                    meds.update({redact(x) for x in d[name].astype(str).str.strip() if x})
            lab = t.get(self.cfg.tables.labs.table)
            if lab is not None and col(lab, "procedure_name"):
                labs.update({redact(x) for x in lab[col(lab, "procedure_name")].astype(str).str.strip() if x})
            m = t.get("measurement")
            if m is not None:
                raw = m.attrs.get("raw_columns", list(m.columns))
                for shown, r in zip(m.columns, raw):
                    if r in self.pipe.builder.bare or r.endswith("_id"):
                        continue
                    nums = pd.to_numeric(m[shown], errors="coerce").dropna()
                    if len(nums):
                        vitals.setdefault(r, []).append(float(nums.iloc[0]))
            for table in self.cfg.tables.survey_tables:
                sv = t.get(table)
                if sv is None:
                    continue
                raw = sv.attrs.get("raw_columns", list(sv.columns))
                for shown, r in zip(sv.columns, raw):
                    vals = [str(x).strip() for x in sv[shown] if str(x).strip()]
                    labelled = [x for x in vals if x.endswith(")") and "(" in x]
                    if labelled and r not in self.pipe.builder.bare:
                        key = f"{table}: {shown}"
                        survey.setdefault(key, Counter()).update(labelled)

        def top(cnt, n=12):
            return [{"label": k, "visits": c} for k, c in cnt.most_common(n)]

        def stats(xs):
            s = pd.Series(xs)
            return {"n": int(s.size), "median": round(float(s.median()), 1), "min": round(float(s.min()), 1),
                    "max": round(float(s.max()), 1)}
        return {"n_visits": len(ids), "visits": ids,
                "diagnoses": top(dx), "medications": top(meds), "lab_tests": top(labs),
                "visit_months": [{"label": k, "visits": months[k]} for k in sorted(months)],
                "sources": [{"label": k, "visits": sources[k]} for k in
                            ("clinic note", "no clinic note", "transcript", "survey", "labs") if k in sources],
                "vitals": [{"label": k, **stats(xs)} for k, xs in sorted(vitals.items())],
                "survey": [{"question": q, "answers": top(c, 8)} for q, c in list(survey.items())[:8]]}
