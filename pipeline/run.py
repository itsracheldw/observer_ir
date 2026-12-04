"""The run command (protocol section 7, steps 9, 10 and 12): every model ranks all 104 visits for every query.

For each requested model (and the models it needs: S4 fuses S1 and S3, S4b fuses S2 and S3, S5 and S5b break exact
ties by S4's ranking), it scores every passage, takes each visit's best passage (MaxP), ranks the visits with the
shared seeded tie order, and writes:
- results/runs/<model>.run: TREC run files for the 200 queries (visit IDs and scores only; git-ignored);
- results/runs/redteam_<model>.run: the same for the red-team queries (main models only, protocol 4.6);
- results/runs/timing_raw.json and results/timing/timing.csv: one-time setup and per-query times (protocol 4.5);
- results/runs/context_counts.json, when S2 runs: per query and visit, the counts of the query's (expanded) terms
  that ConText marks affirmed, negated, historical, family and hypothetical (the supervised re-ranker's inputs,
  protocol 3.3; counts only);
- results/manifest.json: commit, tag, data fingerprint, file hashes, model revisions, vocabularies, versions,
  device, seed and run times (docs/OUTPUTS.md section 1).

With --no-demographics it runs the demographic check instead (protocol 4.6): the same models on the visit text
without the race, ethnicity and birth columns of `person` and `provider`, written as
results/runs/nodemo_<model>.run (no timing, no red-team queries). A cross-encoder reuses the main run's cached score
for every passage whose text is unchanged and scores only the passages that changed, so this run does not cost a
second full S5 run; run the main S5 first.

It reads no labels, so running it is not scoring. The passages are those of the token check (protocol 3.1), the same
for every model.

Timing (protocol 4.5): setup = building the index (S1, S2), the ConText pass (S2, S2b), embedding every passage (S3)
or loading the cross-encoder (S5, S5b), measured once. Per query = wall-clock time to rank all 104 visits with
everything loaded; a fusion model's time includes the models it fuses, and S5's includes S4's, which it needs for its
tie order. S3's embedding time is kept with its cache, so a run that reuses cached embeddings reports the time they
took to make. Cross-encoder scores are cached per query with the seconds they took and the device that made them, so
a long S5 run can stop and resume, or run on another machine (protocol 3.5: S5 on a Databricks GPU), without
changing a number. The cache folder is keyed by the model, its revision and the passages' content, so it matches on
any copy of the data that yields the same passages; the model is loaded only when a query is not cached, and its
load time and device are kept in the folder (setup.json), so the timing table reports the machine that scored.

Prints counts and times only, never record text.
"""
import hashlib
from collections import Counter
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pipeline import config
from pipeline.ranking import maxp, rank, ranks, rrf, tie_order, write_run

DEPENDS = {"S1": (), "S2": (), "S2a": (), "S2b": (), "S3": (), "S4": ("S1", "S3"), "S4b": ("S2", "S3"),
           "S5": ("S4",), "S5b": ("S4",)}
FUSED = {"S4": ("S1", "S3"), "S4b": ("S2", "S3")}
CROSS_ENCODERS = ("S5", "S5b")


def resolve(models):
    """The requested models and everything they need, dependencies first, each once."""
    order = []

    def add(m):
        if m not in DEPENDS:
            raise ValueError(f"unknown model {m!r}; known: {', '.join(DEPENDS)}")
        for d in DEPENDS[m]:
            add(d)
        if m not in order:
            order.append(m)
    for m in models:
        add(m)
    return order


def visit_scores(passages, passage_scores, visits):
    """MaxP visit scores for every visit; a visit with no passage (none in this corpus) gets the lowest score."""
    best = maxp(passages, passage_scores)
    floor = min(best.values()) - 1.0 if best else 0.0
    return {v: best.get(v, floor) for v in visits}


# ---------------------------------------------------------------- scorers (passage scores for one query)


class Scorers:
    """Builds each model's passage scorer once, timing its setup. `factories` replaces the real S3, S5 and S5b
    (unit tests use made-up ones)."""

    def __init__(self, passages, fingerprint, cache_dir=None, factories=None, reuse_passages=None):
        self.passages, self.fingerprint = passages, fingerprint
        self.reuse_passages = reuse_passages      # the main run's passages, whose cross-encoder scores can be reused
        self.cache_dir = Path(cache_dir or config.CACHE_DIR)
        self.factories = factories or {}
        self.setup, self._shared, self.fns = {}, {}, {}
        self.devices = {}                         # model -> device label, where it differs from the run's device

    def _timed(self, key, build):
        if key not in self._shared:
            t0 = time.perf_counter()
            self._shared[key] = (build(), time.perf_counter() - t0)
        return self._shared[key]

    def _bm25(self):
        from pipeline.models import bm25
        return self._timed("bm25", lambda: bm25.BM25([p.text for p in self.passages]))

    def _tagger(self):
        from pipeline.models import clinical
        return self._timed("tagger", clinical.ContextTagger)

    def _mentions(self):
        from pipeline.models import clinical
        tagger, _ = self._tagger()
        return self._timed("mentions", lambda: clinical.passage_mentions(self.passages, tagger))

    def _expander(self):
        from pipeline.models import clinical
        return self._timed("expander", clinical.Expander)

    def get(self, model):
        if model not in self.fns:
            self.fns[model] = self._build(model)
        return self.fns[model]

    def _build(self, model):
        if model == "S1":
            from pipeline.models import bm25
            index, t = self._bm25()
            self.setup[model] = t
            return lambda text: index.score(bm25.query_weights(text))
        if model in ("S2", "S2a", "S2b"):
            from pipeline.models import clinical
            index, t = self._bm25()
            expand, context = model in ("S2", "S2a"), model in ("S2", "S2b")
            tagger, t_tag = self._tagger()
            mentions, t_men = self._mentions() if context else (None, 0.0)
            expander, t_exp = self._expander() if expand else (None, 0.0)
            self.setup[model] = t + t_tag + t_men + t_exp
            s2 = clinical.ClinicalBM25(index, mentions, expander, tagger, expand=expand, context=context)
            return s2.score
        if model == "S3":
            return self._dense()
        if model in CROSS_ENCODERS:
            return self._cross_encoder(model)
        raise ValueError(f"{model} is a fusion model; it has no passage scorer")

    def _dense(self):
        from pipeline.models import neural
        t0 = time.perf_counter()
        make = self.factories.get("S3")
        s3 = make(self.passages) if make else neural.DenseRetriever(self.passages, cache_dir=self.cache_dir,
                                                                    fingerprint=self.fingerprint)
        seconds = time.perf_counter() - t0
        side = Path(str(s3.cache_path) + ".seconds.json") if getattr(s3, "cache_path", None) else None
        if side and getattr(s3, "from_cache", False) and side.exists():
            seconds = json.loads(side.read_text(encoding="utf-8"))["seconds"]
        elif side:
            side.write_text(json.dumps({"seconds": seconds}), encoding="utf-8")
        self.setup["S3"] = seconds
        return s3.score

    def _cross_encoder(self, model):
        """A cached cross-encoder whose model is loaded on the first query not in the cache. Its setup time and
        device come from the cache folder's setup.json when another machine made it."""
        from pipeline.models import neural
        folder = self.cross_encoder_folder(model, self.passages)
        side = folder / "setup.json"

        def build():
            t0 = time.perf_counter()
            make = self.factories.get(model)
            if make:
                scorer = make()
            else:
                scorer = neural.QwenRerankScorer() if model == "S5" else neural.MedCPTScorer()
            seconds = time.perf_counter() - t0
            folder.mkdir(parents=True, exist_ok=True)
            loads = json.loads(side.read_text(encoding="utf-8")) if side.exists() else {}
            loads.setdefault(current_label(), {"seconds": seconds, "batch": config.RERANK_BATCH})
            side.write_text(json.dumps(loads, indent=1), encoding="utf-8")
            return scorer

        self.setup[model] = 0.0                      # set by settle_cross_encoders() from the device that scored
        reuse = None
        if self.reuse_passages:
            reuse = (self.cross_encoder_folder(model, self.reuse_passages), [p.text for p in self.reuse_passages])
        return CachedCrossEncoder(self.passages, build, folder, reuse=reuse)

    def cross_encoder_folder(self, model, passages):
        """Keyed by model, revision and the passages' content (not the files' bytes), so a cache made on another
        copy of the data is found whenever the passages are the same."""
        from pipeline.models import neural
        name = config.RERANK_MODEL if model == "S5" else config.MEDCPT_MODEL
        rev = (config.MODEL_REVISIONS.get(name) or "latest")[:12]
        return self.cache_dir / f"{model}_{rev}_{neural.passages_key(passages)}"


class CachedCrossEncoder:
    """A cross-encoder whose scores for each query are saved with the seconds they took, so an interrupted run
    resumes where it stopped and reports the same times. `last_seconds` is the recorded time of the last call.

    `reuse` = (another run's cache folder, that run's passage texts): when that run has scored the query, its score is
    taken for every passage with the same text and only the other passages are scored (the demographic check)."""

    def __init__(self, passages, build, folder, reuse=None):
        self.passages, self.texts = passages, [p.text for p in passages]
        self.build, self.folder = build, Path(folder)
        self._retriever = None
        self.reuse = reuse
        self.last_seconds = None
        self.rescored = 0                         # passages scored afresh while reusing another run's scores
        self.devices = Counter()                  # device -> queries it scored, of those served so far

    @property
    def retriever(self):
        if self._retriever is None:
            from pipeline.models import neural
            self._retriever = neural.CrossEncoderRetriever(self.passages, scorer=self.build())
        return self._retriever

    def path(self, text):
        return self.folder / (hashlib.sha256(text.encode("utf-8")).hexdigest()[:20] + ".npz")

    def __call__(self, text):
        path = self.path(text)
        if path.exists():
            saved = np.load(path)
            self.last_seconds = float(saved["seconds"])
            self.devices[str(saved["device"]) if "device" in saved.files else current_label()] += 1
            return saved["scores"]
        t0 = time.perf_counter()
        scores = self._reused(text, path.name)
        if scores is None:
            scores = self.retriever.score(text)
        self.last_seconds = time.perf_counter() - t0
        path.parent.mkdir(parents=True, exist_ok=True)
        self.devices[current_label()] += 1
        np.savez(path, scores=scores, seconds=self.last_seconds, device=current_label())
        return scores

    def _reused(self, text, filename):
        if not self.reuse:
            return None
        folder, texts = self.reuse
        other = Path(folder) / filename
        if not other.exists():
            return None
        known = dict(zip(texts, np.load(other)["scores"]))
        new = sorted({t for t in self.texts if t not in known})
        if new:
            known.update(zip(new, np.asarray(self.retriever.scorer(text, new), dtype=float)))
        self.rescored += len(new)
        return np.array([known[t] for t in self.texts], dtype=float)


# ---------------------------------------------------------------- ranking every query


def rank_queries(models, queries, passages, visits, ties, scorers, progress=print):
    """{model: {qid: order}}, {model: {qid: {visit: score}}}, {model: {qid: seconds}} for the resolved models.
    `queries` is a list of (query_id, cleaned text)."""
    orders, scores, seconds = {}, {}, {}
    for model in resolve(models):
        orders[model], scores[model], seconds[model] = {}, {}, {}
        fn = None if model in FUSED else scorers.get(model)
        t_model = time.perf_counter()
        for n, (qid, text) in enumerate(queries, 1):
            t0 = time.perf_counter()
            if model in FUSED:
                a, b = FUSED[model]
                vs = rrf([orders[a][qid], orders[b][qid]])
                vs = {v: vs.get(v, 0.0) for v in visits}
                order = rank(vs, ties[qid])
                own = time.perf_counter() - t0
                secs = own + seconds[a][qid] + seconds[b][qid]
            else:
                raw = fn(text)
                t_scored = time.perf_counter()
                vs = visit_scores(passages, raw, visits)
                before = ranks(orders["S4"][qid]) if model in CROSS_ENCODERS else None
                order = rank(vs, ties[qid], before)
                if isinstance(fn, CachedCrossEncoder):       # the recorded scoring time, from the cache or not
                    secs = fn.last_seconds + (time.perf_counter() - t_scored) + seconds["S4"][qid]
                else:
                    secs = time.perf_counter() - t0
            orders[model][qid], scores[model][qid], seconds[model][qid] = order, vs, secs
            if model in CROSS_ENCODERS and (n % 10 == 0 or n == len(queries)):
                progress(f"   {model}: {n} of {len(queries)} queries ({time.perf_counter() - t_model:.0f}s so far)")
        progress(f"   {model}: {len(queries)} queries ranked")
    return orders, scores, seconds



def context_counts(scorers, queries, passages, visits):
    """{qid: {visit: [affirmed, negated, historical, family, hypothetical]}} from S2's query plan and the passage
    mentions S2 already computed (protocol 3.3)."""
    from pipeline.models import clinical
    s2 = scorers.get("S2").__self__
    out = {}
    for qid, text in queries:
        weights, _ = s2.plan(text)
        counts = clinical.mention_counts(s2.mentions, weights, passages)
        out[qid] = {str(v): list(counts.get(v, [0, 0, 0, 0, 0])) for v in visits}
    return out


# ---------------------------------------------------------------- outputs


def write_runs(out_dir, orders, scores, prefix=""):
    """One TREC run file per model: results/runs/<prefix><model>.run."""
    for model in orders:
        write_run(Path(out_dir) / f"{prefix}{model}.run", orders[model], scores[model], model)


def timing_rows(seconds, setup, device, devices=None):
    """docs/OUTPUTS.md: model, setup_seconds, median_ms_per_query, p95_ms_per_query, n_queries, device. A fusion
    model's setup is the sum of the models it fuses; S5's includes S4's when both ran here. `devices` gives a model's
    own device where it differs (S5 scored on a Databricks GPU): its setup is then its own model load on that device
    (protocol 3.5), and its per-query time = the GPU's scoring + S4 and MaxP on this machine."""
    devices = devices or {}

    def total_setup(m):
        own = setup.get(m, 0.0)
        if devices.get(m) and devices[m] != device:
            return own
        return own + sum(total_setup(d) for d in DEPENDS[m])
    rows = []
    for m, per_q in seconds.items():
        ms = np.array(list(per_q.values())) * 1000
        rows.append([m, round(total_setup(m), 3), round(float(np.median(ms)), 3),
                     round(float(np.percentile(ms, 95)), 3), len(ms), devices.get(m) or device])
    return rows


def write_timing(out_dir, reports_dir, seconds, setup, device, devices=None):
    import csv
    devices = devices or {}
    raw = {m: {"setup_seconds_own": setup.get(m, 0.0), "per_query_seconds": per_q,
               "device": devices.get(m) or device} for m, per_q in seconds.items()}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "timing_raw.json").write_text(json.dumps(raw, indent=1), encoding="utf-8")
    path = Path(reports_dir) / "timing" / "timing.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "setup_seconds", "median_ms_per_query", "p95_ms_per_query", "n_queries", "device"])
        w.writerows(timing_rows(seconds, setup, device, devices))
    return path


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True,
                              check=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def update_manifest(reports_dir, fields):
    """Merge `fields` into results/manifest.json (later steps add the privacy and metric checks)."""
    path = Path(reports_dir) / "manifest.json"
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    current.update(fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=1), encoding="utf-8")
    return path


def run_fields(corpus, models, device, started, finished, passages, n_split, token_info, red_team):
    from core import knowledge
    from pipeline.data import sha256_file
    lock = config.ROOT / "requirements.lock"
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_tag": git("describe", "--exact-match", "--tags", "HEAD"),
        "git_uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
        "data_fingerprint": corpus.fingerprint,
        "queries_sha256": sha256_file(config.QUERIES_CSV),
        "labels_sha256": sha256_file(config.LABELS_CSV) if config.LABELS_CSV.exists() else None,
        "red_team_sha256": sha256_file(config.RED_TEAM_CSV) if red_team else None,
        "model_revisions": dict(config.MODEL_REVISIONS),
        "vocab_versions": knowledge.status(),
        "python_version": platform.python_version(),
        "requirements_lock_sha256": sha256_file(lock) if lock.exists() else None,
        "device": device, "seed": config.SEED, "rerank_batch": config.RERANK_BATCH,
        "models_run": models, "passages_total": len(passages), "passages_split_for_token_limit": n_split,
        "token_check": token_info,
        "run_started": started, "run_finished": finished,
    }


# ---------------------------------------------------------------- inputs


def load_red_team(path=None):
    """[(query_id, cleaned text)] from data/red_team_queries.csv (protocol 4.6), or [] if the file is not there."""
    import csv
    from pipeline.queries import clean
    path = Path(path or config.RED_TEAM_CSV)
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return [(r["query_id"], clean(r["query"])) for r in csv.DictReader(fh)]


def current_device(models):
    if not any(m in ("S3", "S5", "S5b") for m in resolve(models)):
        return "cpu"
    from pipeline.models import neural
    return neural.device()


def current_label():
    """This machine's device label (protocol 3.5), for cached cross-encoder scores."""
    try:
        from pipeline.models import neural
        return neural.device_label()
    except ImportError:                       # no torch: nothing could have run on a GPU
        return "cpu"


def model_devices(scorers):
    """{model: device label} for cross-encoders, from the devices that made their scores (protocol 3.5: S5 on a
    Databricks GPU). Several devices are listed most-used first."""
    return {m: ", ".join(d for d, _ in fn.devices.most_common())
            for m, fn in scorers.fns.items() if isinstance(fn, CachedCrossEncoder) and fn.devices}


def settle_cross_encoders(scorers):
    """Each cross-encoder's setup = the model load time on the device that scored most of its queries (its
    setup.json keeps one entry per device), and {model: {device: {seconds, batch}}} for the manifest."""
    loads = {}
    for m, fn in scorers.fns.items():
        if not isinstance(fn, CachedCrossEncoder):
            continue
        side = fn.folder / "setup.json"
        entries = json.loads(side.read_text(encoding="utf-8")) if side.exists() else {}
        loads[m] = entries
        if fn.devices:
            top = fn.devices.most_common(1)[0][0]
            scorers.setup[m] = entries.get(top, {}).get("seconds", 0.0)
    return loads


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- the command


def main(argv=None):
    import argparse
    from pipeline.data import load_corpus
    from pipeline.models import neural
    from pipeline.passages import build_passages
    from pipeline.queries import load_queries

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(config.MAIN_MODELS),
                    help="comma-separated, e.g. S1,S2 or S5 (dependencies are added); default the five main models")
    ap.add_argument("--no-red-team", action="store_true", help="skip the red-team queries")
    ap.add_argument("--first", type=int, help="only the first N queries (a smoke test; ties as in the full run)")
    ap.add_argument("--no-demographics", action="store_true",
                    help="the demographic check (protocol 4.6): writes nodemo_<model>.run; run the main models first")
    args = ap.parse_args(argv)
    if args.no_demographics:
        return main_no_demographics(args)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    started = now()

    print("Loading the corpus and queries")
    corpus = load_corpus()
    queries = load_queries()
    ties = tie_order([q.query_id for q in queries], corpus.visits)
    todo = [(q.query_id, q.text) for q in queries][:args.first]
    print(f"   {len(corpus.visits)} visits, {len(todo)} of {len(queries)} queries, models {', '.join(resolve(models))}")

    print("Passages and the token check (protocol 3.1)")
    limits, token_info = neural.token_limits(queries)
    passages, n_split = build_passages(corpus, limits=limits)
    print(f"   {len(passages)} passages, {n_split} windows split to fit {token_info['limit']} tokens; "
          f"passages key {neural.passages_key(passages)} (must match on the Mac and the GPU, protocol 3.5)")

    device = current_device(models)
    if device != "cpu":
        device = current_label()                  # e.g. "mps" or "cuda: NVIDIA A10", the same label everywhere
    print(f"Ranking (device {device}, cross-encoder batch {config.RERANK_BATCH})")
    scorers = Scorers(passages, corpus.fingerprint)
    orders, scores, seconds = rank_queries(models, todo, passages, corpus.visits, ties, scorers)
    write_runs(config.RUNS_DIR, orders, scores)
    settle_cross_encoders(scorers)
    devices = model_devices(scorers)
    timing = write_timing(config.RUNS_DIR, config.REPORTS_DIR, seconds, scorers.setup, device, devices)
    if "S2" in orders:
        (config.RUNS_DIR / "context_counts.json").write_text(
            json.dumps(context_counts(scorers, todo, passages, corpus.visits)), encoding="utf-8")

    red_team = [] if args.no_red_team else load_red_team()
    main_models = [m for m in resolve(models) if m in config.MAIN_MODELS]
    if red_team and main_models:
        print(f"Red-team queries ({len(red_team)}, protocol 4.6)")
        rt_ties = tie_order([q for q, _ in red_team], corpus.visits)
        rt_orders, rt_scores, _ = rank_queries(main_models, red_team, passages, corpus.visits, rt_ties, scorers)
        write_runs(config.RUNS_DIR, {m: rt_orders[m] for m in main_models},
                   {m: rt_scores[m] for m in main_models}, prefix="redteam_")

    fields = run_fields(corpus, resolve(models), device, started, now(), passages, n_split, token_info,
                        bool(red_team))
    fields["model_devices"] = model_devices(scorers)      # after the red-team queries too (protocol 3.5)
    fields["cross_encoder_loads"] = settle_cross_encoders(scorers)   # device -> load seconds and batch size
    manifest = update_manifest(config.REPORTS_DIR, fields)
    print(f"Wrote run files to {config.show(config.RUNS_DIR)}/, {config.show(timing)} and {config.show(manifest)}")
    for row in timing_rows(seconds, scorers.setup, device, devices):
        print(f"   {row[0]}: setup {row[1]:.1f}s, median {row[2]:.1f} ms per query, 95th percentile {row[3]:.1f} ms")


def main_no_demographics(args):
    """The demographic check's runs (protocol 4.6): see the module docstring."""
    from pipeline.data import load_corpus
    from pipeline.models import neural
    from pipeline.passages import build_passages
    from pipeline.queries import load_queries

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    started = now()
    print("Loading the corpus without the demographic columns (protocol 4.6)")
    corpus = load_corpus(drop_demographics=True)
    for table, cols in corpus.counts.get("dropped_columns", {}).items():
        print(f"   {table}: left out {', '.join(cols) or 'nothing'}")
    queries = load_queries()
    ties = tie_order([q.query_id for q in queries], corpus.visits)       # the same tie order as the main run
    todo = [(q.query_id, q.text) for q in queries][:args.first]
    limits, token_info = neural.token_limits(queries)
    passages, n_split = build_passages(corpus, limits=limits)
    main_passages = None
    if any(m in CROSS_ENCODERS for m in resolve(models)):
        main_passages, _ = build_passages(load_corpus(), limits=limits)
    print(f"   {len(passages)} passages ({n_split} split); models {', '.join(resolve(models))}")
    scorers = Scorers(passages, corpus.fingerprint, reuse_passages=main_passages)
    orders, scores, _ = rank_queries(models, todo, passages, corpus.visits, ties, scorers)
    write_runs(config.RUNS_DIR, orders, scores, prefix="nodemo_")
    rescored = {m: fn.rescored for m, fn in scorers.fns.items() if isinstance(fn, CachedCrossEncoder)}
    update_manifest(config.REPORTS_DIR, {"no_demographics_run": {
        "models_run": resolve(models), "dropped_columns": corpus.counts.get("dropped_columns", {}),
        "passages_total": len(passages), "passages_split_for_token_limit": n_split,
        "cross_encoder_passages_rescored": rescored, "git_commit": git("rev-parse", "HEAD"),
        "run_started": started, "run_finished": now()}})
    print(f"Wrote nodemo_<model>.run to {config.show(config.RUNS_DIR)}/; passages rescored: {rescored or 'none'}")


if __name__ == "__main__":
    sys.exit(main())
