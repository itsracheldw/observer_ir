"""The neural models (masterplan 3.2): S3's Qwen3-Embedding-0.6B and S5a/S5b's MedCPT cross-encoder, loaded from
the pinned local copies in models_cache/ (scripts/download_models.py), fp32, with the input-length guard on.
Deterministic fake models stand in for them in tests and fixture runs (OBSERVER_FAKE_MODELS=1); a run made with
fake models is marked as such in every output."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from observer_eval.infra.device import pick_device
from observer_eval.infra.guards import InputError, check_lengths

_WORD = re.compile(r"[a-z0-9]+")


def model_entry(cfg, name: str) -> dict:
    lock = Path(cfg.paths.models_lock)
    if not lock.exists():
        raise InputError(f"model lock {lock} not found: run `make models` first")
    data = json.loads(lock.read_text(encoding="utf-8"))
    if name not in data:
        raise InputError(f"model {name} not in {lock}: run `make models` first")
    entry = data[name]
    path = Path(entry["path"])
    if not path.is_absolute():
        path = Path(cfg.paths.models_cache) / path
    if not path.exists():
        raise InputError(f"model files for {name} not found at {path}: run `make models` (or copy models_cache/)")
    entry = dict(entry)
    entry["path"] = path
    return entry


# ---------------------------------------------------------------- fakes (tests and fixture runs only)


def _hash_vec(text: str, dim: int = 256) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for w in _WORD.findall(text.lower()):
        h = int(hashlib.md5(w.encode()).hexdigest(), 16)
        v[h % dim] += 1.0 if (h >> 8) % 2 else -1.0
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class FakeDense:
    revision = "fake"
    name = "fake-dense"

    def __init__(self, cfg):
        self.max_tokens = int(cfg.models.dense.max_tokens)

    def count(self, text: str) -> int:
        return len(text.split()) + 2

    def encode(self, texts, is_query: bool):
        check_lengths([self.count(t) for t in texts], self.max_tokens, "S3 inputs")
        return np.stack([_hash_vec(t) for t in texts]) if texts else np.zeros((0, 256), dtype=np.float32)


class FakeCross:
    revision = "fake"
    name = "fake-cross"

    def __init__(self, cfg):
        self.max_tokens = int(cfg.passages.token_limit)

    def count(self, query: str, text: str) -> int:
        return len(query.split()) + len(text.split()) + 3

    def score(self, query: str, texts):
        check_lengths([self.count(query, t) for t in texts], self.max_tokens, "cross-encoder inputs")
        q = set(_WORD.findall(query.lower()))
        out = []
        for t in texts:
            w = _WORD.findall(t.lower())
            overlap = sum(1 for x in w if x in q) / (1 + len(w)) ** 0.5
            jitter = int(hashlib.md5((query + "\x00" + t).encode()).hexdigest()[:6], 16) / 16 ** 6 * 1e-3
            out.append(overlap + jitter)
        return np.asarray(out, dtype=float)


# ---------------------------------------------------------------- real models


class QwenDense:
    def __init__(self, cfg):
        import torch
        from sentence_transformers import SentenceTransformer
        entry = model_entry(cfg, cfg.models.dense.name)
        self.name, self.revision = cfg.models.dense.name, entry["revision"]
        self.device = pick_device(cfg.runs.device)
        self.model = SentenceTransformer(str(entry["path"]), device=self.device,
                                         model_kwargs={"torch_dtype": torch.float32})
        self.max_tokens = int(cfg.models.dense.max_tokens)
        self.model.max_seq_length = self.max_tokens
        self.task = cfg.models.dense.task
        self.batch = int(cfg.models.dense.batch)

    def count(self, text: str) -> int:
        return len(self.model.tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])

    def encode(self, texts, is_query: bool):
        inputs = [f"Instruct: {self.task}\nQuery:{t}" if is_query else t for t in texts]
        check_lengths([self.count(t) for t in inputs], self.max_tokens, "S3 inputs")
        emb = self.model.encode(inputs, batch_size=self.batch, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(emb, dtype=np.float32)


class MedCPTCross:
    def __init__(self, cfg):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        entry = model_entry(cfg, cfg.models.cross.name)
        self.name, self.revision = cfg.models.cross.name, entry["revision"]
        self.torch = torch
        self.device = pick_device(cfg.runs.device)
        self.tok = AutoTokenizer.from_pretrained(str(entry["path"]))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(entry["path"]), torch_dtype=torch.float32).to(self.device).eval()
        self.max_tokens = int(cfg.models.cross.max_tokens)
        self.batch = int(cfg.models.cross.batch)

    def count(self, query: str, text: str) -> int:
        return len(self.tok(query, text, truncation=False)["input_ids"])

    def score(self, query: str, texts):
        if not texts:
            return np.zeros(0)
        enc = self.tok([query] * len(texts), list(texts), truncation=False)
        lengths = [len(x) for x in enc["input_ids"]]
        check_lengths(lengths, self.max_tokens, "cross-encoder inputs")
        order = np.argsort(lengths, kind="stable")
        out = np.empty(len(texts), dtype=float)
        with self.torch.inference_mode():
            for s in range(0, len(order), self.batch):
                idx = order[s:s + self.batch]
                batch = self.tok([query] * len(idx), [texts[i] for i in idx], padding=True, truncation=False,
                                 return_tensors="pt").to(self.device)
                logits = self.model(**batch).logits.reshape(len(idx), -1)[:, 0]
                out[idx] = logits.float().cpu().numpy()
        return out


def load_dense(cfg):
    return FakeDense(cfg) if cfg.models.fake else QwenDense(cfg)


def load_cross(cfg):
    return FakeCross(cfg) if cfg.models.fake else MedCPTCross(cfg)


def cross_counter(cfg):
    """count(query, text) -> tokens of the (query, passage) pair, without loading the model weights."""
    if cfg.models.fake:
        return FakeCross(cfg).count
    from transformers import AutoTokenizer
    entry = model_entry(cfg, cfg.models.cross.name)
    tok = AutoTokenizer.from_pretrained(str(entry["path"]))
    return lambda q, t: len(tok(q, t, truncation=False)["input_ids"])
