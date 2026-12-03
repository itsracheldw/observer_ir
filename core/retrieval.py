"""Retrieval: baselines, hybrid fusion, and the Milestone 3 system, all driven by one config.

A config is a dict:
    methods      which rankers to run: "bm25", "tfidf", or a local embedding model from DENSE_MODELS ("minilm",
                 "bge", "e5"). Two or more are fused with reciprocal rank fusion.
    chunk_words  words per chunk for the keyword rankers (overlap is 1/8 of this)
    dense_chunk_words  words per chunk for embedding models (MiniLM reads ~256 tokens, bge/e5 ~512)
    expand       add clinical synonyms/abbreviations to the query (core.clinical.expand_query)
    cross_encoder  None, or a key of CROSS_ENCODERS: re-score the top `pool` visits by reading query and passage
                 together (slower, usually more precise than embeddings)
    rerank       re-score the top `pool` visits by how the concept is mentioned (affirmed/negated/family/historical)
    pool         how many fused visits the rerankers look at
    depth        None, an int, or {method: int}: how many candidate visits each ranker passes into fusion
                 (None = max(k, pool), the earlier behaviour). Swept by eval/chunk_sweep.py.
    min_rel      None, or a fraction: drop results scoring below min_rel x the top score (dynamic result count)
    ltr          None, or the path of a trained ranker (core/ltr.py): rank the keyword candidates by its predicted
                 probability of relevance instead of the hand-set fusion and context weights
    intent_guard with ltr: for questions that ask for a denial, family history or past history, rank visits that
                 mention the concept that way first (core.clinical context labels), ordered by the learned score.
                 The ranker was trained without any labeled denial or family-history question and learned to push
                 denials down; remove the guard once L32, L33, N11 and N18 are hand-labeled and it is retrained.

All models are open source and run locally (downloaded once from Hugging Face, then cached).

SYSTEMS holds the named configurations used by the harness, the ablations and the service.
"""
import os
import re

from pathlib import Path

import numpy as np

from core import clinical

TOP_K = 20
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
RRF_K = 60
# name -> (Hugging Face model, query prefix, passage prefix). Prefixes are what each model was trained with.
DENSE_MODELS = {
    "minilm": (MINILM, "", ""),
    "bge": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ", ""),
    "e5": ("intfloat/e5-small-v2", "query: ", "passage: "),
    # Qwen3 embedding model (0.6B; 32k-token context, so it reads whole 512-word chunks). Needs transformers>=4.51.
    "qwen3": ("Qwen/Qwen3-Embedding-0.6B",
              "Instruct: Given a researcher's question, retrieve clinic visit notes that answer it\nQuery: ", ""),
}
# Cross-encoders read the question and a passage together (better at denials, family history, paraphrase than scores
# computed separately). msmarco: general web search; medcpt: NCBI MedCPT, trained on PubMed search logs; qwen3rr:
# Qwen3-Reranker-0.6B converted to a sentence-transformers sequence classifier (qwen3rr4b: the 4B model, GPU only).
CROSS_ENCODERS = {"msmarco": "cross-encoder/ms-marco-MiniLM-L-6-v2", "medcpt": "ncbi/MedCPT-Cross-Encoder",
                  "qwen3rr": "tomaarsen/Qwen3-Reranker-0.6B-seq-cls", "qwen3rr4b": "tomaarsen/Qwen3-Reranker-4B-seq-cls"}

BASE = {"methods": ["bm25"], "chunk_words": 512, "dense_chunk_words": 512, "expand": False, "rerank": False, "pool": 50,
        "cross_encoder": None, "ce_weight": 0.5, "ce_top": 20, "min_rel": None, "ltr": None, "agg": "max", "depth": None,
        "intent_guard": False}
AGGREGATIONS = ("max", "mean", "max_mean", "top75")
SYSTEMS = {
    # Milestone 2 baselines
    "bm25": {**BASE, "methods": ["bm25"]},
    "tfidf": {**BASE, "methods": ["tfidf"]},
    "minilm": {**BASE, "methods": ["minilm"]},
    # Milestone 3: hybrid retrieval, then the full system
    "hybrid": {**BASE, "methods": ["bm25", "minilm"], "dense_chunk_words": 180},
    "observer": {**BASE, "methods": ["bm25", "minilm"], "dense_chunk_words": 180, "expand": True, "rerank": True},
    # the same pipeline without the dense model, for machines that can't download MiniLM
    "observer_sparse": {**BASE, "methods": ["bm25", "tfidf"], "expand": True, "rerank": True},
    # Milestone 4 experiments: other local embedding models, a cross-encoder reranker
    "bge": {**BASE, "methods": ["bge"], "dense_chunk_words": 180},
    "e5": {**BASE, "methods": ["e5"], "dense_chunk_words": 180},
    "observer_bge": {**BASE, "methods": ["bm25", "bge"], "dense_chunk_words": 180, "expand": True, "rerank": True},
    "observer_ce": {**BASE, "methods": ["bm25", "tfidf"], "expand": True, "cross_encoder": "msmarco", "rerank": True},
    # the learned re-ranker, then a cross-encoder re-scores its top ce_top visits: score = (1 - w) p + w ce
    # (w = ce_weight, chosen on dev by eval/cross_encoder_eval.py)
    "observer_ltr_ce": {**BASE, "methods": ["bm25", "tfidf"], "expand": True, "ltr": "models/ltr.json",
                        "intent_guard": True, "cross_encoder": "medcpt"},
    "observer_ltr_qrr": {**BASE, "methods": ["bm25", "tfidf"], "expand": True, "ltr": "models/ltr.json",
                         "intent_guard": True, "cross_encoder": "qwen3rr"},
    # the learned re-ranker, then Claude (OBSERVER_RERANK_LLM, remote: needs OBSERVER_ALLOW_REMOTE_LLM=1) grades its
    # top 20 redacted passages 0-3; see core/llm_rerank.py
    "observer_ltr_llm": {**BASE, "methods": ["bm25", "tfidf"], "expand": True, "ltr": "models/ltr.json",
                         "intent_guard": True, "llm_rerank": True},
    # learned ranker over the same keyword candidates (train first: python eval/train_ranker.py)
    "observer_ltr": {**BASE, "methods": ["bm25", "tfidf"], "expand": True, "ltr": "models/ltr.json", "intent_guard": True},
    # Qwen3 embeddings (TA recommendation): alone, fused with BM25, and in the full pipeline
    "qwen3": {**BASE, "methods": ["qwen3"]},
    "hybrid_qwen3": {**BASE, "methods": ["bm25", "qwen3"]},
    "observer_qwen3": {**BASE, "methods": ["bm25", "qwen3"], "expand": True, "rerank": True},
    # chunk sweep winner on dev (128-word chunks, visit score = average chunk); see eval/chunk_sweep.py
    "observer_mean": {**BASE, "methods": ["bm25", "tfidf"], "chunk_words": 128, "agg": "mean", "expand": True, "rerank": True},
    # the search the tool agent uses when it does its own query expansion (no hand-written synonyms)
    "agent_sparse": {**BASE, "methods": ["bm25", "tfidf"], "rerank": True},
}
NEEDS_DOWNLOAD = {name for name, c in SYSTEMS.items() if set(c["methods"]) & set(DENSE_MODELS) or c["cross_encoder"]}



def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def make_chunks(corpus, chunk_words):
    """Overlapping word windows per visit; diagnosis, codes, medications and date go at the top of every chunk."""
    overlap = chunk_words // 8
    chunks = []
    for doc in corpus:
        header = (f"diagnosis: {doc.get('diagnosis', '')} | icd: {doc.get('icd_code', '')} | "
                  f"medications: {doc.get('medications', '')} | date: {doc.get('visit_date', '')}")
        words = doc["text"].split()
        for start in range(0, max(len(words) - overlap, 1), chunk_words - overlap):
            chunks.append({"doc_id": doc["doc_id"], "text": header + "\n" + " ".join(words[start:start + chunk_words])})
    return chunks


def rank_visits(scores, chunks, k, agg="max"):
    """Chunk scores -> visits. Returns [(doc_id, visit score, best chunk index)], best first.

    agg decides how a visit's chunk scores become one visit score:
        max       the best chunk (default: one strong passage is enough)
        mean      the average chunk (rewards visits that discuss the topic throughout)
        max_mean  0.5 x best + 0.5 x average
        top75     the average of the chunks at or above the visit's 75th-percentile chunk score
    """
    scores = np.asarray(scores, dtype=float)
    if agg == "max":
        ranked, seen = [], set()
        for i in np.argsort(-scores, kind="stable"):
            doc_id = chunks[i]["doc_id"]
            if doc_id not in seen:
                seen.add(doc_id)
                ranked.append((doc_id, float(scores[i]), int(i)))
            if len(ranked) == k:
                break
        return ranked
    per = {}
    for i, c in enumerate(chunks):
        per.setdefault(c["doc_id"], []).append(i)
    out = []
    for doc_id, idx in per.items():
        s = scores[idx]
        if agg == "mean":
            v = s.mean()
        elif agg == "max_mean":
            v = 0.5 * s.max() + 0.5 * s.mean()
        elif agg == "top75":
            v = s[s >= np.percentile(s, 75)].mean()
        else:
            raise ValueError(f"unknown aggregation {agg!r}; use one of {AGGREGATIONS}")
        out.append((doc_id, float(v), int(idx[int(np.argmax(s))])))
    out.sort(key=lambda x: -x[1])
    return out[:k]


def multi_query_search(searcher, queries, k=TOP_K):
    """Run several phrasings of one question and fuse them with reciprocal rank fusion (query expansion done by an
    LLM or by the agent). Returns results in the same shape as Searcher.search."""
    fused, keep = {}, {}
    for q in dict.fromkeys(q for q in queries if q and q.strip()):
        for rank, r in enumerate(searcher.search(q, k=max(k, searcher.cfg["pool"])), 1):
            fused[r["doc_id"]] = fused.get(r["doc_id"], 0.0) + 1.0 / (RRF_K + rank)
            keep.setdefault(r["doc_id"], r)
    return [{**keep[d], "score": s} for d, s in sorted(fused.items(), key=lambda x: -x[1])][:k]


class _BM25:
    def __init__(self, chunks):
        from rank_bm25 import BM25Okapi
        self.index = BM25Okapi([tokenize(c["text"]) for c in chunks], k1=1.5, b=0.75)

    def scores(self, query):
        return self.index.get_scores(tokenize(query))


class _TFIDF:
    def __init__(self, chunks):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))
        self.matrix = self.vec.fit_transform([c["text"] for c in chunks])

    def scores(self, query):
        return (self.matrix @ self.vec.transform([query]).T).toarray().ravel()


_LOADED = {}  # models are loaded once per process


def _load(kind, name):
    if (kind, name) not in _LOADED:
        import sentence_transformers as st
        _LOADED[(kind, name)] = st.SentenceTransformer(name) if kind == "dense" else _cross_model(st, name)
    return _LOADED[(kind, name)]


def _cross_model(st, name):
    """A cross-encoder. LLM-based ones (Qwen3-Reranker) ship without a padding id in the model config, and transformers
    then refuses any batch larger than one; take it from the tokenizer."""
    model = st.CrossEncoder(name)
    tok, cfg = getattr(model, "tokenizer", None), getattr(getattr(model, "model", None), "config", None)
    if tok is not None and cfg is not None and getattr(cfg, "pad_token_id", None) is None:
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        cfg.pad_token_id = tok.pad_token_id
    return model


_EMBEDDED = {}  # (model, hash of the chunk texts) -> embeddings, so systems sharing chunks embed them once per process
_CHUNK_VECS = {}  # (model name, hash of one chunk) -> its vector: a corpus with a few changed or added visits (the red
                  # team's planted visits) embeds only those, not every visit again
EMBED_MAX_TOKENS = 1024  # longer inputs are cut: a 512-word chunk + header fits; whole visits would be very slow


def _cached_encode(model, name, texts):
    """Embeddings of the chunk texts, saved in data/Tables/.embeddings/ (beside the data, which git ignores) so the
    service starts in seconds after the first time instead of re-embedding every visit (15 minutes with Qwen3 on Colab).
    A file is keyed by the model and the exact texts, so changed data or chunking simply makes a new one."""
    import hashlib
    from core.data import TABLES
    key = hashlib.sha1((name + "\x00" + "\x00".join(texts)).encode("utf-8")).hexdigest()[:16]
    # OBSERVER_EMBED_CACHE: another folder for the cache, e.g. on the Penn Drive in Colab, so a new runtime doesn't
    # embed everything again (the data's own temporary copy is deleted with the runtime)
    folder = Path(os.environ["OBSERVER_EMBED_CACHE"]) if os.getenv("OBSERVER_EMBED_CACHE") else TABLES / ".embeddings"
    path = folder / f"{re.sub(r'[^A-Za-z0-9._-]', '_', name)}-{key}.npy"
    if (TABLES / "note.csv").exists() and path.exists() and texts:
        cached = np.load(path)
        probe = np.asarray(model.encode(texts[:1], normalize_embeddings=True, batch_size=1), dtype=np.float32)
        # use the file only if this model still embeds the first chunk the same way (a different or updated model
        # under the same name gives different vectors, and then everything is embedded again)
        if cached.shape == (len(texts), probe.shape[1]) and np.allclose(cached[0], probe[0], atol=1e-3):
            _remember(name, texts, cached)
            return cached
        for k in [k for k in _CHUNK_VECS if k[0] == name]:  # the model changed: forget its old vectors too
            del _CHUNK_VECS[k]
    emb = _encode_missing(model, name, texts)
    if (TABLES / "note.csv").exists():
        folder.mkdir(parents=True, exist_ok=True)
        np.save(path, np.asarray(emb, dtype=np.float32))
    return emb


def _chunk_key(name, text):
    import hashlib
    return name, hashlib.sha1(text.encode("utf-8")).hexdigest()


def _remember(name, texts, emb):
    for t, e in zip(texts, emb):
        _CHUNK_VECS[_chunk_key(name, t)] = e


def _encode_missing(model, name, texts):
    """Embed only the chunks this process hasn't embedded with this model yet; reuse the rest."""
    missing = list(dict.fromkeys(t for t in texts if _chunk_key(name, t) not in _CHUNK_VECS))
    if missing:
        progress = {"show_progress_bar": True} if os.getenv("OBSERVER_PROGRESS") == "1" else {}  # warm_index.py
        _remember(name, missing, np.asarray(model.encode(missing, normalize_embeddings=True, batch_size=16, **progress),
                                            dtype=np.float32))
    return np.stack([_CHUNK_VECS[_chunk_key(name, t)] for t in texts]) if texts else np.zeros((0, 0), dtype=np.float32)


class _Dense:
    def __init__(self, chunks, key):
        import hashlib
        self.name, self.q_prefix, p_prefix = DENSE_MODELS[key]
        self.model = _load("dense", self.name)
        if getattr(self.model, "max_seq_length", None) and self.model.max_seq_length > EMBED_MAX_TOKENS:
            self.model.max_seq_length = EMBED_MAX_TOKENS
        texts = [p_prefix + c["text"] for c in chunks]
        cache_key = (id(self.model), hashlib.sha1("\x00".join(texts).encode("utf-8")).hexdigest())
        if cache_key not in _EMBEDDED:
            _EMBEDDED[cache_key] = _cached_encode(self.model, self.name, texts)
        self.emb = _EMBEDDED[cache_key]

    def scores(self, query):
        return self.emb @ self.model.encode([self.q_prefix + query], normalize_embeddings=True)[0]


def _ranker(method, chunks):
    if method == "bm25":
        return _BM25(chunks)
    if method == "tfidf":
        return _TFIDF(chunks)
    if method in DENSE_MODELS:
        return _Dense(chunks, method)
    raise ValueError(f"unknown retrieval method {method!r}")


def cross_encode(query, results, key, words=256):
    """Re-score results by a cross-encoder reading (query, passage) together; returns scores in (0, 1)."""
    model = _load("cross", CROSS_ENCODERS[key])
    pairs = [(query, " ".join(r["chunk"].split()[:words])) for r in results]
    logits = np.asarray(model.predict(pairs), dtype=float).ravel()
    return 1 / (1 + np.exp(-logits))


def blend_cross_encoder(query, results, key, weight, top):
    """Re-score the top `top` results: (1 - weight) * learned probability + weight * cross-encoder score. The rest keep
    (1 - weight) * probability, so they stay below any re-scored visit the cross-encoder rates at all. weight 0 = the
    learned re-ranker alone, 1 = the cross-encoder alone (over the same candidates)."""
    head, tail = results[:top], results[top:]
    for r, ce in zip(head, cross_encode(query, head, key)):
        r["ce"] = float(ce)
        r["score"] = (1 - weight) * r["score"] + weight * float(ce)
    for r in tail:
        r["score"] = (1 - weight) * r["score"]
    return sorted(head, key=lambda r: -r["score"]) + tail


class RankerMismatch(ValueError):
    """models/ltr.json was trained on different data than the data on this machine."""


def check_ranker_data(spec, path, corpus=None):
    """Stop when the trained ranker came from other data (e.g. notes only, before the transcripts): its features and
    weights would not fit. It matches when the data files are identical (spec["data"]) or when the loaded records are
    (spec["content"], which ignores line endings and unused files). Checked only where the Observer data is present
    and transcripts are on, so the notes-only comparison and tests on small invented corpora still run."""
    from core.data import TABLES, fingerprint, transcripts_on
    if not transcripts_on() or not (TABLES / "note.csv").exists() or not spec.get("data"):
        return
    current = fingerprint(TABLES)
    if spec["data"] == current:
        return
    here = _real_records_fingerprint(current, TABLES)  # the data on this machine, whatever corpus this Searcher was given
    if spec.get("content") and spec["content"] == here:
        return
    raise RankerMismatch(f"{Path(path).name} was trained on data {spec['data']}"
                         + (f" (records {spec['content']})" if spec.get("content") else "")
                         + f", but the data here is {current} (records {here})"
                         + ". Pull the retrained models/ltr.json, or retrain it: python eval/train_ranker.py --test")


_RECORDS = {}


def _real_records_fingerprint(file_fp, tables):
    """Records fingerprint of data/Tables, computed once per data version (loading all visits takes a few seconds)."""
    if file_fp not in _RECORDS:
        from core.data import content_fingerprint, load_visits
        _RECORDS[file_fp] = content_fingerprint(load_visits(tables))
    return _RECORDS[file_fp]


class Searcher:
    def __init__(self, corpus, config):
        if not corpus:
            raise ValueError("no visits to search: data/Tables is missing or empty. Copy the Observer export into "
                             "data/Tables (it is never in git), then run python scripts/check_setup.py")
        self.cfg = {**BASE, **config}
        self.visits = {d["doc_id"]: d for d in corpus}
        size = lambda m: self.cfg["dense_chunk_words"] if m in DENSE_MODELS else self.cfg["chunk_words"]
        sizes = {size(m) for m in self.cfg["methods"]}
        chunk_sets = {n: make_chunks(corpus, n) for n in sizes}
        self.chunks = {m: chunk_sets[size(m)] for m in self.cfg["methods"]}
        self.rankers = {m: _ranker(m, self.chunks[m]) for m in self.cfg["methods"]}
        if self.cfg["cross_encoder"]:
            _load("cross", CROSS_ENCODERS[self.cfg["cross_encoder"]])  # fail at build time, not on the first query
        self.ltr = None
        if self.cfg["ltr"]:
            from core.ltr import ROOT as _root, Ranker
            path = Path(self.cfg["ltr"])
            path = path if path.is_absolute() else _root / path
            if not path.exists():
                raise FileNotFoundError(f"no trained ranker at {path}; run python eval/train_ranker.py")
            self.ltr = Ranker.load(path)
            check_ranker_data(self.ltr.spec, path, corpus)
            dense = self.ltr.spec.get("dense")
            if dense and dense not in self.rankers:  # a re-ranker trained with semantic features needs its embeddings
                self.chunks[dense] = make_chunks(corpus, self.cfg["dense_chunk_words"])
                try:
                    self.rankers[dense] = _ranker(dense, self.chunks[dense])
                except ImportError as e:
                    raise ImportError(f"models/ltr.json uses {dense} embeddings: pip install -r requirements-dense.txt "
                                      f"({e})") from e

    def depth(self, method, k):
        """Candidate visits ranker `method` passes into fusion (config "depth"; default max(k, pool))."""
        d = self.cfg["depth"]
        if isinstance(d, dict):
            d = d.get(method)
        return int(d) if d else max(k, self.cfg["pool"])

    def search(self, query, k=TOP_K):
        """Return up to k results: {doc_id, score, chunk, context} best first.

        The query is normalized first (look-alike letters, invisible and control characters). A query with no
        searchable words returns nothing, and keyword rankers only return visits that share at least one word with
        the query, so unrelated visits are never presented as matches."""
        query = clinical.normalize_query(query)
        if not tokenize(query):
            return []
        if self.ltr is not None:
            from core.ltr import candidates
            results = self.ltr.rank(candidates(self, query, max(k, self.cfg["pool"], self.ltr.spec.get("depth") or 0), self.ltr.spec.get("dense")))
            if self.cfg["cross_encoder"] and results:
                results = blend_cross_encoder(query, results, self.cfg["cross_encoder"], self.cfg["ce_weight"],
                                              self.cfg["ce_top"])
            if self.cfg.get("llm_rerank") and results:
                from core.llm_rerank import llm_rerank
                results = llm_rerank(query, results, self.cfg["ce_top"])
            intent = clinical.query_intent(query) & {"negated", "family", "historical"}
            if self.cfg["intent_guard"] and intent:
                # visits that mention the concept the way the question asks come first; the learned probability p
                # orders each group. (1 + p) / 2 and p / 2 keep scores sorted and in 0-1 for the relative cutoff.
                # When some visits do mention it that way, only those are returned: "family history of diabetes"
                # must not be padded with visits where the patient has diabetes (real-data red team, 27 Nov).
                matched = [r for r in results if any((r["context"] or {}).get(i, 0) > 0 for i in intent)]
                for r in results:
                    r["score"] = (1 + r["score"]) / 2 if r in matched else r["score"] / 2
                results = sorted(matched or results, key=lambda r: -r["score"])
            if self.cfg["min_rel"] and results and results[0]["score"] > 0:
                results = [r for r in results if r["score"] >= self.cfg["min_rel"] * results[0]["score"]]
            return results[:k]
        q = clinical.expand_query(query) if self.cfg["expand"] else query
        runs = {}
        for m, r in self.rankers.items():
            sc = np.asarray(r.scores(q), dtype=float)
            run = rank_visits(sc, self.chunks[m], self.depth(m, k), self.cfg["agg"])
            runs[m] = run if m in DENSE_MODELS else [x for x in run if x[1] > 0]
        if not any(runs.values()):
            return []
        runs = {m: run for m, run in runs.items() if run}
        if len(runs) == 1:
            m = next(iter(runs))
            fused = {d: (s, self.chunks[m][i]["text"]) for d, s, i in runs[m]}
        else:  # reciprocal rank fusion; keep the best chunk from the first method that found the visit
            fused = {}
            for m, run in runs.items():
                for rank, (d, _, i) in enumerate(run, start=1):
                    s, text = fused.get(d, (0.0, self.chunks[m][i]["text"]))
                    fused[d] = (s + 1.0 / (RRF_K + rank), text)
        results = [{"doc_id": d, "score": s, "chunk": text, "context": None} for d, (s, text) in fused.items()]
        results.sort(key=lambda r: -r["score"])
        if self.cfg["cross_encoder"]:
            head = results[: self.cfg["pool"]]
            for r, sc in zip(head, cross_encode(query, head, self.cfg["cross_encoder"])):
                r["score"] = float(sc)
            results = sorted(head, key=lambda r: -r["score"]) + results[self.cfg["pool"]:]
        if self.cfg["rerank"]:
            intent = clinical.query_intent(query)
            head = results[: self.cfg["pool"]]
            for r in head:
                r["context"] = clinical.classify_mentions(self.visits[r["doc_id"]], query)
                r["score"] *= clinical.context_factor(r["context"], intent)
            results = sorted(head, key=lambda r: -r["score"]) + results[self.cfg["pool"]:]
        if self.cfg["min_rel"] and results and results[0]["score"] > 0:
            results = [r for r in results if r["score"] >= self.cfg["min_rel"] * results[0]["score"]]
        return results[:k]

    def __call__(self, query):
        """model_fn interface used by the harness: query -> ranked visit IDs."""
        return [r["doc_id"] for r in self.search(query)]
