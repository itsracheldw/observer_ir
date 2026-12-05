"""Caches on persistent storage (masterplan 3.5): embeddings keyed by model revision + passage content hash;
cross-encoder scores keyed by model revision, query text and passage content hash, with the seconds each query
took and the device. Each run writes its own shard, so two clusters never write the same file, and an
interrupted run resumes from its shard. Files are written atomically."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np


def _atomic_write_bytes(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj) -> None:
    _atomic_write_bytes(Path(path), json.dumps(obj, indent=1, sort_keys=True).encode("utf-8"))


def _safe(name: str) -> str:
    return name.replace("/", "__").replace(":", "_")


class EmbeddingStore:
    def __init__(self, cache_dir: Path, model: str, revision: str, shard: str):
        self.dir = Path(cache_dir) / "embeddings" / f"{_safe(model)}__{revision}" / shard
        self.path = self.dir / "vectors.npz"
        self.meta_path = self.dir / "meta.json"
        self.vectors: dict[str, np.ndarray] = {}
        if self.path.exists():
            data = np.load(self.path)
            self.vectors = {k: data[k] for k in data.files}
        self.meta = json.loads(self.meta_path.read_text()) if self.meta_path.exists() else {}

    def missing(self, hashes) -> list[str]:
        return [h for h in dict.fromkeys(hashes) if h not in self.vectors]

    def add(self, hashes, vecs) -> None:
        for h, v in zip(hashes, vecs):
            self.vectors[h] = np.asarray(v, dtype=np.float32)
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / f"vectors.tmp{os.getpid()}.npz"
        np.savez(tmp, **self.vectors)
        os.replace(tmp, self.path)

    def matrix(self, hashes) -> np.ndarray:
        return np.stack([self.vectors[h] for h in hashes]) if hashes else np.zeros((0, 1), dtype=np.float32)

    def save_meta(self, **kv):
        self.meta.update(kv)
        atomic_write_json(self.meta_path, self.meta)


class CrossStore:
    def __init__(self, cache_dir: Path, model: str, revision: str, shard: str):
        self.dir = Path(cache_dir) / "cross" / f"{_safe(model)}__{revision}" / shard

    def _path(self, query: str) -> Path:
        return self.dir / (hashlib.sha1(query.encode("utf-8")).hexdigest()[:24] + ".json")

    def load(self, query: str) -> dict:
        p = self._path(query)
        if not p.exists():
            return {"scores": {}, "seconds": None, "device": None}
        return json.loads(p.read_text(encoding="utf-8"))

    def save(self, query: str, entry: dict) -> None:
        atomic_write_json(self._path(query), entry)
