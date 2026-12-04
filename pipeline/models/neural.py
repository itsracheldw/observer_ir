"""S3 (dense), S5 (Qwen3 cross-encoder) and S5b (MedCPT cross-encoder), and the passage token check (protocol 3.1-3.3).

Every model runs locally, on the Apple GPU (MPS) when there is one, in fp32, with the Hugging Face revision pinned in
config.MODEL_REVISIONS. Each produces one score per passage; MaxP and the shared tie order (pipeline/ranking.py) do
the rest, as for S1 and S2.

- S3, Qwen3-Embedding-0.6B: cosine similarity of L2-normalized embeddings. Queries get the model card's instruction
  format, "Instruct: {task}\\nQuery:{query}", with config.TASK_TEXT word for word; passages get no instruction.
  Passage embeddings are cached by model revision, data fingerprint and the passages themselves (protocol 3.5).
- S5, Qwen3-Reranker-0.6B, zero-shot: the model card's prompt (a fixed system line, then "<Instruct>: {task}\\n
  <Query>: {query}\\n<Document>: {passage}"), and the score is the probability of "yes" against "no" at the last
  position. Same task text as S3.
- S5b, MedCPT-Cross-Encoder: the (query, passage) pair, score = the model's single logit.

No input is ever truncated: the token check splits any passage that would not fit (pipeline/passages.py), and the
scorers stop with an error if an input is still over its model's limit.

Torch, transformers and sentence-transformers are imported only when a model is loaded, so the unit tests run
without them. Nothing here prints record text.
"""
import hashlib
from pathlib import Path

import numpy as np

from pipeline import config

# ---------------------------------------------------------------- prompts (model cards)

QWEN_RERANK_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
                      "the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
                      "<|im_start|>user\n")
QWEN_RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def embed_query_text(query, task=config.TASK_TEXT):
    """S3's query input, in the Qwen3-Embedding card's instruction format."""
    return f"Instruct: {task}\nQuery:{query}"


def qwen_rerank_body(query, passage, task=config.TASK_TEXT):
    """S5's user turn, as in the Qwen3-Reranker card; the fixed prefix and suffix go around it."""
    return f"<Instruct>: {task}\n<Query>: {query}\n<Document>: {passage}"


def qwen_rerank_ids(tokenizer, query, passage, task=config.TASK_TEXT):
    """The token IDs S5 reads for one (query, passage): prefix + body + suffix, tokenized as the card does."""
    prefix = tokenizer.encode(QWEN_RERANK_PREFIX, add_special_tokens=False)
    suffix = tokenizer.encode(QWEN_RERANK_SUFFIX, add_special_tokens=False)
    body = tokenizer(qwen_rerank_body(query, passage, task), add_special_tokens=False)["input_ids"]
    return prefix + body + suffix


def medcpt_ids(tokenizer, query, passage):
    """The token IDs S5b reads for one (query, passage): [CLS] query [SEP] passage [SEP]."""
    return tokenizer(query, passage, add_special_tokens=True)["input_ids"]


# ---------------------------------------------------------------- loading


def device_label(name=None):
    """The device as recorded with timings: the GPU's name on CUDA (e.g. "cuda: NVIDIA A10"), else "mps" or "cpu"."""
    name = name or device()
    if str(name).startswith("cuda"):
        import torch
        return f"cuda: {torch.cuda.get_device_name(0)}"
    return str(name)


def device():
    """"mps" on an Apple GPU, else "cpu" (override with OBSERVER_DEVICE, e.g. "cuda" on the A10). Recorded with every
    run."""
    import os
    if os.getenv("OBSERVER_DEVICE"):
        return os.getenv("OBSERVER_DEVICE")
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def revision(model_name):
    return config.MODEL_REVISIONS.get(model_name)


def load_tokenizer(model_name, padding_side=None):
    from transformers import AutoTokenizer
    kw = {"padding_side": padding_side} if padding_side else {}
    return AutoTokenizer.from_pretrained(model_name, revision=revision(model_name), **kw)


# ---------------------------------------------------------------- token check (protocol 3.1)


def longest_query(queries, count):
    """The query text with the most tokens under `count` (a function text -> number of tokens)."""
    return max((q.text for q in queries), key=count)


def token_limits(queries, qwen_tokenizer=None, medcpt_tokenizer=None, limit=None, with_medcpt=True):
    """The (count_tokens, budget) pairs pipeline/passages.py splits passages to fit: for each cross-encoder, a
    function giving the full input length of a passage (its own prompt, the task text and the longest query around
    it), and the limit. `with_medcpt=False` drops S5b's tokenizer (the 512-word sensitivity run, protocol 4.4).
    Returns (limits, info) where info holds each tokenizer's longest-query length, for the record."""
    limit = limit or config.PASSAGE_TOKEN_LIMIT
    qt = qwen_tokenizer or load_tokenizer(config.RERANK_MODEL)
    q_long = longest_query(queries, lambda t: len(qwen_rerank_ids(qt, t, "")))
    limits = [(lambda text: len(qwen_rerank_ids(qt, q_long, text)), limit)]
    info = {"limit": limit, "S5_longest_query_input_tokens": len(qwen_rerank_ids(qt, q_long, ""))}
    if with_medcpt:
        mt = medcpt_tokenizer or load_tokenizer(config.MEDCPT_MODEL)
        m_long = longest_query(queries, lambda t: len(medcpt_ids(mt, t, "")))
        limits.append((lambda text: len(medcpt_ids(mt, m_long, text)), limit))
        info["S5b_longest_query_input_tokens"] = len(medcpt_ids(mt, m_long, ""))
    return limits, info


# ---------------------------------------------------------------- S3: dense retrieval


def passages_key(passages):
    """A short hash of the passages (visit, source, index and text), so a cache never serves other passages."""
    h = hashlib.sha256()
    for p in passages:
        h.update(f"{p.visit}\t{p.source}\t{p.index}\t{p.text}\n".encode("utf-8"))
    return h.hexdigest()[:16]


class SentenceTransformerEncoder:
    """Qwen3-Embedding-0.6B through sentence-transformers: fp32, pinned revision, L2-normalized output."""

    def __init__(self, model_name=config.EMBED_MODEL, batch_size=config.EMBED_BATCH):
        import torch
        from sentence_transformers import SentenceTransformer
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, revision=revision(model_name), device=device(),
                                         model_kwargs={"dtype": torch.float32},
                                         processor_kwargs={"padding_side": "left"})

    def encode(self, texts):
        return self.model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


class DenseRetriever:
    """S3. `encoder` is anything with encode(texts) -> L2-normalized rows (default: Qwen3-Embedding)."""

    def __init__(self, passages, encoder=None, cache_dir=None, fingerprint=None):
        self.passages = passages
        self.encoder = encoder or SentenceTransformerEncoder()
        self.cache_path, self.from_cache = None, False      # the run command records the true embedding time
        self.matrix = self._passage_embeddings(cache_dir, fingerprint)

    def _passage_embeddings(self, cache_dir, fingerprint):
        path = None
        if cache_dir and fingerprint:
            rev = (revision(config.EMBED_MODEL) or "latest")[:12]
            path = Path(cache_dir) / f"s3_{rev}_{fingerprint[:12]}_{passages_key(self.passages)}.npy"
            self.cache_path = path
            if path.exists():
                self.from_cache = True
                return np.load(path)
        m = self.encoder.encode([p.text for p in self.passages])
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, m)
        return m

    def score(self, query):
        """Cosine similarity of the query (with its instruction) to every passage."""
        q = self.encoder.encode([embed_query_text(query)])[0]
        return self.matrix @ q


# ---------------------------------------------------------------- S5 and S5b: cross-encoders


class QwenRerankScorer:
    """Qwen3-Reranker-0.6B: P("yes") at the last position, left padding, no truncation."""

    def __init__(self, model_name=config.RERANK_MODEL, batch_size=config.RERANK_BATCH,
                 max_tokens=config.QWEN_RERANK_MAX_TOKENS):
        import torch
        from transformers import AutoModelForCausalLM
        self.torch, self.batch_size, self.max_tokens = torch, batch_size, max_tokens
        self.tokenizer = load_tokenizer(model_name, padding_side="left")
        self.device = device()
        self.model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision(model_name),
                                                          dtype=torch.float32).to(self.device).eval()
        self.yes = self.tokenizer.convert_tokens_to_ids("yes")
        self.no = self.tokenizer.convert_tokens_to_ids("no")

    def __call__(self, query, texts):
        out = []
        for i in range(0, len(texts), self.batch_size):
            ids = [qwen_rerank_ids(self.tokenizer, query, t) for t in texts[i:i + self.batch_size]]
            too_long = max(len(x) for x in ids)
            if too_long > self.max_tokens:
                raise ValueError(f"S5 input of {too_long} tokens is over {self.max_tokens}; it would be truncated")
            batch = self.tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                logits = self.model(**batch).logits[:, -1, :]
            out.append(yes_probability(logits, self.yes, self.no))
        return np.concatenate(out) if out else np.zeros(0)


def yes_probability(last_logits, yes_id, no_id):
    """P(yes) from the last position's logits, softmax over the "no" and "yes" tokens only (the card's score)."""
    import torch
    pair = torch.stack([last_logits[:, no_id], last_logits[:, yes_id]], dim=1)
    return torch.nn.functional.log_softmax(pair, dim=1)[:, 1].exp().float().cpu().numpy()


class MedCPTScorer:
    """MedCPT-Cross-Encoder: the single logit for (query, passage); 512 tokens at most, no truncation."""

    def __init__(self, model_name=config.MEDCPT_MODEL, batch_size=config.RERANK_BATCH,
                 max_tokens=config.PASSAGE_TOKEN_LIMIT):
        import torch
        from transformers import AutoModelForSequenceClassification
        self.torch, self.batch_size, self.max_tokens = torch, batch_size, max_tokens
        self.tokenizer = load_tokenizer(model_name)
        self.device = device()
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, revision=revision(model_name), dtype=torch.float32).to(self.device).eval()

    def __call__(self, query, texts):
        out = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i:i + self.batch_size]
            longest = max(len(medcpt_ids(self.tokenizer, query, t)) for t in chunk)
            if longest > self.max_tokens:
                raise ValueError(f"S5b input of {longest} tokens is over {self.max_tokens}; it would be truncated")
            enc = self.tokenizer([query] * len(chunk), chunk, padding=True, truncation=False,
                                 return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                out.append(self.model(**enc).logits.squeeze(dim=1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


class CrossEncoderRetriever:
    """S5 or S5b over every passage of all 104 visits. `scorer(query, texts) -> scores` (default: Qwen3-Reranker)."""

    def __init__(self, passages, scorer=None):
        self.passages = passages
        self.texts = [p.text for p in passages]
        self.scorer = scorer or QwenRerankScorer()

    def score(self, query):
        return np.asarray(self.scorer(query, self.texts), dtype=float)
