"""Run the retrieval models (masterplan 3.5): every model ranks all 104 visits for every query, from one shared
set of passages, and writes TREC run files, timing and caches. Never loads the label file.

    Pipeline(cfg, run_tag="run1").run_main()                 # S1, S3, S4, S5b, then S2 (timed alone)
    Pipeline(cfg, run_tag="run2").run_main()                 # S5a (S1, S3, S4 built for its tie order only)
    Pipeline(cfg, run_tag="run1").run_redteam()              # red-team queries, the run's own models
    Pipeline(cfg, run_tag="run1", variant="demographic").run_variant("nodemo")
"""
from __future__ import annotations

import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from observer_eval.corpus.document_builder import CorpusBuilder
from observer_eval.corpus.passages import fit_to_tokens, make_passages, passages_key
from observer_eval.infra.cache import CrossStore, EmbeddingStore, atomic_write_json
from observer_eval.infra.device import device_label, pick_device
from observer_eval.infra.guards import InputError, InputTooLong
from observer_eval.infra.timing import Timer, write_timing
from observer_eval.io.dictionary import load_dictionary
from observer_eval.io.queries import load_queries, load_red_team
from observer_eval.io.tables import load_tables
from observer_eval.io.transcripts import load_transcripts
from observer_eval.retrieval import neural
from observer_eval.retrieval.common import (best_passages, Tokenizer, clean_query, maxp, rank, run_scores_for_file, tie_order,
                                            write_trec)

DEPENDS = {"S1": (), "S2": (), "S2a": (), "S2b": (), "S3": (), "S4": ("S1", "S3"), "S4b": ("S2", "S3"),
           "S5a": ("S4",), "S5b": ("S4",)}
CROSS = ("S5a", "S5b")
VARIANTS = {None: {}, "demographic": {"demographic": True}, "no_affect": {"no_affect": True},
            "repeat_structured": {"structured_everywhere": True}, "p128": {"words": 128, "overlap": 25},
            "p512": {"words": 512, "overlap": 100, "no_token_fit": True}}


def resolve(models) -> list[str]:
    out = []

    def add(m):
        if m not in DEPENDS:
            raise ValueError(f"unknown model {m}; known: {sorted(DEPENDS)}")
        for d in DEPENDS[m]:
            add(d)
        if m not in out:
            out.append(m)
    for m in models:
        add(m)
    return out


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parents[2], timeout=10).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def input_hashes(cfg) -> dict:
    """SHA-256 of the query, red-team and label files this run read (merge refuses runs that read different ones)."""
    from observer_eval.report.manifest import sha256_file
    return {k: sha256_file(cfg.paths[k]) for k in ("queries", "red_team", "labels")}


def check_inputs_match_repo(cfg) -> None:
    """Real runs read the query and red-team files from DATA_ROOT (e.g. a Databricks volume): they must be the
    files committed in the repo's data/, so the runs score exactly the queries the masterplan names."""
    if cfg.models.fake:
        return
    from observer_eval.report.manifest import sha256_file
    repo = Path(__file__).resolve().parents[2] / "data"
    for key, name in (("queries", "queries_original.csv"), ("red_team", "red_team_queries.csv")):
        used, committed = Path(cfg.paths[key]), repo / name
        if committed.exists() and used.resolve() != committed.resolve() and sha256_file(used) != sha256_file(committed):
            raise InputError(f"{used} differs from the repo's data/{name}: run `make layout ARGS=--copy-from-repo` "
                             f"so the run reads the committed file")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def say(msg: str) -> None:
    print(msg, flush=True)


class Pipeline:
    def __init__(self, cfg, run_tag: str = "run1", variant: str | None = None, log=say,
                 cache_tag: str | None = None, track_best: bool = False):
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant}; known: {[v for v in VARIANTS if v]}")
        self.cfg, self.run_tag, self.variant, self.log = cfg, run_tag, variant, log
        self.cache_tag = cache_tag or run_tag     # embedding cache shard (the app reuses run 1's embeddings)
        self.track_best = track_best              # record each visit's best passage (the app's snippets)
        self.best: dict = {}
        opts = VARIANTS[variant]
        self.opts = opts
        self.seed = int(cfg.seed)
        self.device = pick_device(cfg.runs.device)
        self.device_label = device_label(self.device) if not cfg.models.fake else f"fake models on {self.device}"
        log(f"[{run_tag}{'/' + variant if variant else ''}] loading data")
        tables = load_tables(cfg)
        transcripts, self.transcript_report = load_transcripts(cfg)
        dictionary = load_dictionary(cfg)
        self.builder = CorpusBuilder(cfg, tables, transcripts, dictionary,
                                     demographic=opts.get("demographic", False),
                                     no_affect=opts.get("no_affect", False))
        self.docs = self.builder.build()
        self.visits = list(self.builder.visit_ids)
        words = int(opts.get("words", cfg.passages.words))
        overlap = int(opts.get("overlap", cfg.passages.overlap))
        passages, rep = make_passages(self.docs, words, overlap, opts.get("structured_everywhere", False))
        self.queries = load_queries(cfg)
        if not opts.get("no_token_fit"):
            count = neural.cross_counter(cfg)
            cleaned = [clean_query(q.text) for q in self.queries]
            longest = max(cleaned, key=lambda q: count(q, "")) if cleaned else ""
            self.longest_query_tokens = count(longest, "")
            passages, rep2 = fit_to_tokens(passages, lambda t: count(longest, t), int(cfg.passages.token_limit), rep)
            rep = rep2
        else:
            self.longest_query_tokens = None
        self.passages = passages
        self.passage_report = rep
        self.key = passages_key(passages)
        self.out = Path(cfg.paths.results_root) / "runs" / run_tag
        self.tok = Tokenizer(cfg)
        self._models: dict = {}
        self._setup: dict[str, float] = {}
        self._dense_store = None
        log(f"   {len(self.visits)} visits, {len(passages)} passages (key {self.key}), "
            f"{rep.windows_split_for_tokens} windows split for the token limit, device {self.device_label}")

    # ---------------------------------------------------------------- models

    def _s1(self):
        if "S1" not in self._models:
            from observer_eval.retrieval.s1_bm25 import S1BM25
            with Timer() as t:
                self._models["S1"] = S1BM25(self.passages, self.cfg, self.tok)
            self._setup["S1"] = t.seconds
        return self._models["S1"]

    def _s2(self, name):
        if name not in self._models:
            from observer_eval.retrieval.knowledge import Knowledge
            from observer_eval.retrieval.s2_clinical import S2Clinical
            with Timer() as t:
                know = Knowledge(self.cfg.paths.vocab_dir, self.cfg, self.tok.stop) if name in ("S2", "S2a") else None
                ctx = self._context() if name in ("S2", "S2b") else None
                self._models[name] = S2Clinical(self.passages, self.cfg, self.tok, know, ctx, name=name)
            self._setup[name] = t.seconds
        return self._models[name]

    def _context(self):
        if "_context" not in self._models:
            from observer_eval.retrieval.context import ContextEngine
            self._models["_context"] = ContextEngine()
        return self._models["_context"]

    def _s3(self):
        if "S3" not in self._models:
            with Timer() as t_load:
                enc = neural.load_dense(self.cfg)
            store = EmbeddingStore(self.cfg.paths.cache_dir, enc.name, enc.revision, self.cache_tag)
            hashes = [p.hash for p in self.passages]
            missing = store.missing(hashes)
            embed_seconds = None
            if missing:
                by_hash = {p.hash: p.text for p in self.passages}
                chunk = 256                                  # save as it goes: a stopped run resumes where it left off
                done, t0 = 0, time.time()
                with Timer() as te:
                    for i in range(0, len(missing), chunk):
                        part = missing[i:i + chunk]
                        store.add(part, enc.encode([by_hash[h] for h in part], is_query=False))
                        done += len(part)
                        el = time.time() - t0
                        eta = el / done * (len(missing) - done)
                        print(f"   S3 embedding passages: {done}/{len(missing)} · {el / 60:.1f} min so far · "
                              f"about {eta / 60:.0f} min left", flush=True)
                if len(missing) == len(set(hashes)):       # a full embedding: this is the setup time
                    embed_seconds = te.seconds
                    store.save_meta(embed_seconds=te.seconds, n_embedded=len(missing))
            if embed_seconds is None:                       # embeddings came from the cache: their recorded time
                embed_seconds = float(store.meta.get("embed_seconds") or 0.0)
            self._models["S3"] = (enc, store.matrix(hashes))
            self._setup["S3"] = t_load.seconds + embed_seconds
        return self._models["S3"]

    def _cross(self):
        if "_cross" not in self._models:
            with Timer() as t:
                self._models["_cross"] = neural.load_cross(self.cfg)
            self._setup["_cross_load"] = t.seconds
        return self._models["_cross"]

    def _cross_store(self, model: str):
        rev = self._cross_revision()
        shard = f"{self.run_tag}-{model}" + (f"-{self.variant}" if self.variant else "")
        own = CrossStore(self.cfg.paths.cache_dir, self.cfg.models.cross.name, rev, shard)
        reuse = CrossStore(self.cfg.paths.cache_dir, self.cfg.models.cross.name, rev, f"{self.run_tag}-{model}") \
            if self.variant else None
        return own, reuse

    def _cross_revision(self):
        if self.cfg.models.fake:
            return "fake"
        return neural.model_entry(self.cfg, self.cfg.models.cross.name)["revision"]

    def _cross_scores(self, model, q, idx, stores):
        """(scores aligned with passages, NaN where not scored; seconds spent scoring for this query)."""
        own, reuse = stores
        entry = own.load(q)
        have = dict(entry.get("scores", {}))
        if reuse is not None:
            for h, s in reuse.load(q).get("scores", {}).items():
                have.setdefault(h, s)
        need = [self.passages[i].hash for i in idx]
        missing = list(dict.fromkeys(h for h in need if h not in have))
        seconds = entry.get("seconds")
        if missing:
            by_hash = {p.hash: p.text for p in self.passages}
            enc = self._cross()
            with Timer() as t:
                scores = enc.score(q, [by_hash[h] for h in missing])
            for h, s in zip(missing, scores):
                have[h] = float(s)
            seconds = float(entry.get("seconds") or 0.0) + t.seconds
            own.save(q, {"scores": {h: have[h] for h in set(need) | set(entry.get("scores", {}))},
                         "seconds": seconds, "device": self.device_label})
        out = np.full(len(self.passages), np.nan)
        for i in idx:
            out[i] = have[self.passages[i].hash]
        return out, (seconds or 0.0)

    # ---------------------------------------------------------------- ranking

    def rank_queries(self, models, queries, skip_categories=None, catch_too_long=False, progress_every=10):
        """{model: {qid: (order, scores)}}, {model: {qid: seconds}}, {model: {qid: reason}} for resolved models.
        queries: [(qid, raw text, category)]."""
        skip_categories = skip_categories or {}
        order_models = resolve(models)
        results = {m: {} for m in order_models}
        seconds = {m: {} for m in order_models}
        skipped = {m: {} for m in order_models}
        counts = {}
        for m in order_models:
            cross_stores = self._cross_store(m) if m in CROSS else None
            # one-time setup (index building, model load, embedding every passage) happens here, before any query
            # is timed, so it is reported as setup and never counted as the first query's time
            if m == "S1":
                self._s1()
            elif m in ("S2", "S2a", "S2b"):
                self._s2(m)
            elif m == "S3":
                self._s3()
            t_model = time.perf_counter()
            done = 0
            for qid, raw, category in queries:
                q = clean_query(raw)
                if category in skip_categories.get(m, ()):
                    skipped[m][qid] = f"category {category} skipped for {m} (over the input limit)"
                    continue
                ties = tie_order(qid, self.visits, self.seed)
                try:
                    t0 = time.perf_counter()
                    keep = self.best.setdefault(m, {}) if self.track_best else None
                    if m == "S1":
                        sc = self._s1().score(q)
                        vs = maxp(self.passages, sc, self.visits)
                        if keep is not None:
                            keep[qid] = best_passages(self.passages, sc, self.visits)
                        order = rank(vs, ties)
                        secs = time.perf_counter() - t0
                    elif m in ("S2", "S2a", "S2b"):
                        model = self._s2(m)
                        sc = model.score(q)
                        vs = maxp(self.passages, sc, self.visits)
                        if keep is not None:
                            keep[qid] = best_passages(self.passages, sc, self.visits)
                        order = rank(vs, ties)
                        secs = time.perf_counter() - t0
                        if m == "S2" and model.last_counts is not None:
                            per_visit = {}
                            for p, row in zip(self.passages, model.last_counts):
                                acc = per_visit.setdefault(p.visit, [0, 0, 0, 0, 0])
                                for j in range(5):
                                    acc[j] += int(row[j])
                            counts[qid] = per_visit
                    elif m == "S3":
                        enc, matrix = self._s3()
                        qv = enc.encode([q], is_query=True)[0]
                        sc = matrix @ qv
                        vs = maxp(self.passages, sc, self.visits)
                        if keep is not None:
                            keep[qid] = best_passages(self.passages, sc, self.visits)
                        order = rank(vs, ties)
                        secs = time.perf_counter() - t0
                    elif m in ("S4", "S4b"):
                        a, b = DEPENDS[m]
                        if qid not in results[a] or qid not in results[b]:
                            skipped[m][qid] = f"a model it fuses ({a} or {b}) did not rank this query"
                            continue
                        k = float(self.cfg.rrf_k)
                        ra = {v: i for i, v in enumerate(results[a][qid][0], 1)}
                        rb = {v: i for i, v in enumerate(results[b][qid][0], 1)}
                        vs = {v: 1.0 / (k + ra[v]) + 1.0 / (k + rb[v]) for v in self.visits}
                        order = rank(vs, ties)
                        if keep is not None:   # the passage of whichever fused model ranks the visit higher
                            ba, bb = self.best.get(a, {}).get(qid, {}), self.best.get(b, {}).get(qid, {})
                            keep[qid] = {v: (ba if ra[v] <= rb[v] else bb).get(v, (bb or ba).get(v))
                                         for v in self.visits if v in ba or v in bb}
                        secs = time.perf_counter() - t0 + seconds[a][qid] + seconds[b][qid]
                    elif m in CROSS:
                        if qid not in results["S4"]:
                            skipped[m][qid] = "S4 did not rank this query"
                            continue
                        s4 = results["S4"][qid][0]
                        s4rank = {v: i for i, v in enumerate(s4, 1)}
                        if m == "S5a":
                            idx = list(range(len(self.passages)))
                            sc, cross_secs = self._cross_scores(m, q, idx, cross_stores)
                            t1 = time.perf_counter()
                            vs = maxp(self.passages, sc, self.visits)
                            order = rank(vs, ties, s4rank)
                            if keep is not None:
                                keep[qid] = best_passages(self.passages, sc, self.visits)
                            secs = cross_secs + (time.perf_counter() - t1)
                        else:
                            top = s4[: int(self.cfg.ce_top_visits)]
                            topset = set(top)
                            idx = [i for i, p in enumerate(self.passages) if p.visit in topset]
                            sc, cross_secs = self._cross_scores(m, q, idx, cross_stores)
                            t1 = time.perf_counter()
                            best = maxp([self.passages[i] for i in idx], sc[idx], top)
                            head = rank(best, ties, s4rank)
                            order = head + [v for v in s4 if v not in topset]
                            vs = {v: best[v] for v in top}
                            vs.update({v: -math.inf for v in s4 if v not in topset})
                            if keep is not None:
                                bs4 = self.best.get("S4", {}).get(qid, {})
                                bt = best_passages(self.passages, sc, top, idx)
                                keep[qid] = {**{v: bs4[v] for v in s4 if v not in topset and v in bs4}, **bt}
                            secs = cross_secs + (time.perf_counter() - t1) + seconds["S4"][qid]
                    else:
                        raise ValueError(m)
                except InputTooLong as e:
                    if not catch_too_long:
                        raise
                    skipped[m][qid] = f"not scored: {e}"
                    continue
                results[m][qid] = (order, vs)
                seconds[m][qid] = secs
                done += 1
                if m in CROSS and progress_every and done % progress_every == 0:
                    el = time.perf_counter() - t_model
                    left = len(queries) - done
                    self.log(f"   {m}: {done}/{len(queries)} queries, {el / 60:.1f} min so far, "
                             f"about {el / done * left / 60:.1f} min left")
            self.log(f"   {m}: {len(results[m])} queries ranked"
                     + (f", {len(skipped[m])} skipped" if skipped[m] else ""))
        self.context_counts = counts
        return results, seconds, skipped

    # ---------------------------------------------------------------- writing

    def _write(self, folder: Path, results: dict, models):
        for m in models:
            rk = {q: run_scores_for_file(order, vs) for q, (order, vs) in results[m].items()}
            write_trec(folder / f"{m}.trec", m, rk)

    def _setup_seconds(self, m):
        if m in CROSS:
            return self._setup.get("_cross_load", 0.0)
        if m in ("S4", "S4b"):
            return sum(self._setup.get(d, 0.0) for d in DEPENDS[m])
        return self._setup.get(m, 0.0)

    def _main_queries(self, first=None):
        qs = [(q.query_id, q.text, "") for q in self.queries]
        return qs[:first] if first else qs

    def info(self) -> dict:
        r = self.passage_report
        per = sorted(r.per_visit.values()) if r.per_visit else []
        return {"run": self.run_tag, "variant": self.variant, "passages_key": self.key, "passages_total": r.total,
                "passages_median_per_visit": float(np.median(per)) if per else None,
                "windows_split_for_tokens": r.windows_split_for_tokens, "long_lines_split": r.long_lines_split,
                "longest_query_tokens": self.longest_query_tokens, "n_visits": len(self.visits),
                "per_visit_passages": {str(k): v for k, v in sorted(r.per_visit.items())},
                "corpus_report": self.builder.report.as_dict(),
                "transcript_report": self.transcript_report.__dict__}

    def run_main(self, first=None, no_timing=False):
        cfg = self.cfg
        spec = cfg.runs[self.run_tag]
        owned, support = list(spec.models), list(spec.support)
        started = now()
        check_inputs_match_repo(cfg)
        self.log(f"[{self.run_tag}] ranking {len(self._main_queries(first))} queries with {owned}"
                 + (f" (support: {support})" if support else ""))
        main_order = [m for m in owned if m != "S2"]
        results, seconds, skipped = self.rank_queries(main_order + support, self._main_queries(first))
        if "S2" in owned:
            r2, s2, k2 = self.rank_queries(["S2"], self._main_queries(first))
            results.update(r2), seconds.update(s2), skipped.update(k2)
        self.out.mkdir(parents=True, exist_ok=True)
        own_resolved = [m for m in owned]
        self._write(self.out, results, own_resolved)
        sup = [m for m in resolve(owned + support) if m not in owned]
        if sup:
            self._write(self.out / "support", results, sup)
        if not no_timing:
            for m in owned:
                write_timing(self.out / "timing" / f"{m}.csv", m, self._setup_seconds(m), seconds[m],
                             self.device_label)
        if getattr(self, "context_counts", None):
            atomic_write_json(self.out / "context_counts.json", self.context_counts)
        atomic_write_json(self.out / "passages.json", self.info())
        atomic_write_json(self.out / "skipped.json", {m: v for m, v in skipped.items() if v})
        done = {"run": self.run_tag, "models": owned, "support": sup, "device": self.device_label,
                "fake_models": bool(cfg.models.fake), "git_commit": git_commit(), "passages_key": self.key,
                "inputs": input_hashes(cfg),
                "n_queries": len(self._main_queries(first)), "first": first, "started": started, "finished": now(),
                "python": platform.python_version(), "ce_top_visits": int(cfg.ce_top_visits),
                "model_revisions": self._revisions()}
        atomic_write_json(self.out / f"{self.run_tag}_done.json", done)
        self.log(f"[{self.run_tag}] done: run files in {self.out}")
        return results, seconds, skipped

    def _revisions(self):
        if self.cfg.models.fake:
            return {"dense": "fake", "cross": "fake"}
        out = {}
        for key in ("dense", "cross"):
            name = self.cfg.models[key].name
            try:
                out[name] = neural.model_entry(self.cfg, name)["revision"]
            except Exception:  # noqa: BLE001 - not every run loads every model
                out[name] = None
        return out

    def run_redteam(self, first=None):
        rt = load_red_team(self.cfg)
        owned = list(self.cfg.runs[self.run_tag].models)
        support = list(self.cfg.runs[self.run_tag].support)
        qs = [(q.query_id, q.text, q.category) for q in rt][:first] if first else \
            [(q.query_id, q.text, q.category) for q in rt]
        skip = {m: list(v) for m, v in self.cfg.red_team.skip_categories.items()}
        self.log(f"[{self.run_tag}] red-team queries: {len(qs)}")
        main_order = [m for m in owned if m != "S2"]
        results, _, skipped = self.rank_queries(main_order + support, qs, skip, catch_too_long=True)
        if "S2" in owned:
            r2, _, k2 = self.rank_queries(["S2"], qs, skip, catch_too_long=True)
            results.update(r2), skipped.update(k2)
        folder = self.out / "redteam"
        self._write(folder, results, owned)
        atomic_write_json(folder / "skipped.json", {m: skipped.get(m, {}) for m in owned})
        return results, skipped

    def run_variant(self, label: str, models=None, first=None):
        """A corpus or settings variant (demographic check, sensitivity runs): writes run files only, untimed."""
        owned = list(models or self.cfg.runs[self.run_tag].models)
        results, _, skipped = self.rank_queries(owned, self._main_queries(first))
        folder = self.out / label
        self._write(folder, results, owned)
        meta = self.info()
        meta["dropped_columns"] = self.builder.report.dropped_columns
        atomic_write_json(folder / "variant.json", meta)
        atomic_write_json(folder / "skipped.json", {m: v for m, v in skipped.items() if v})
        return results


def main_cli(argv=None):
    import argparse
    from observer_eval.config import load_config
    ap = argparse.ArgumentParser(description="Run the retrieval models (never loads labels).")
    ap.add_argument("--run", choices=["run1", "run2"], required=True)
    ap.add_argument("--first", type=int, help="only the first N queries (smoke tests)")
    ap.add_argument("--no-timing", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config()
    Pipeline(cfg, a.run).run_main(first=a.first, no_timing=a.no_timing)
    return 0


if __name__ == "__main__":
    sys.exit(main_cli())
