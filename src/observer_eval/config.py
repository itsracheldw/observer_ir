"""Load config/config.yaml, apply the environment overrides and resolve paths.

    cfg = load_config()
    cfg.paths.tables_dir        # a pathlib.Path
    cfg.ce_top_visits           # 20
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]

ENV_PATHS = {"DATA_ROOT": "data_root", "RESULTS_ROOT": "results_root", "MODELS_CACHE": "models_cache",
             "CACHE_DIR": "cache_dir"}


class Config(dict):
    """A dict with attribute access, recursively."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key, value):
        self[key] = value


def _wrap(obj):
    if isinstance(obj, dict) and not isinstance(obj, Config):
        return Config({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve_paths(paths: dict) -> dict:
    out = dict(paths)
    roots = {"data_root": out["data_root"], "results_root": out["results_root"]}
    for key in ("data_root", "results_root"):
        p = Path(str(roots[key]))
        roots[key] = str(p if p.is_absolute() else REPO / p)
    resolved = {}
    for k, v in out.items():
        if v is None:
            resolved[k] = None
            continue
        s = str(v).format(**roots)
        p = Path(s)
        resolved[k] = p if p.is_absolute() else REPO / p
    return resolved


def load_config(path: str | os.PathLike | None = None, overrides: dict | None = None) -> Config:
    path = Path(path or os.getenv("OBSERVER_CONFIG") or REPO / "config" / "config.yaml")
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    extra = os.getenv("OBSERVER_CONFIG_OVERRIDE")
    if extra:
        with open(extra, encoding="utf-8") as fh:
            data = _merge(data, yaml.safe_load(fh) or {})
    for env, key in ENV_PATHS.items():
        if os.getenv(env):
            data["paths"][key] = os.getenv(env)
    if overrides:                                    # explicit overrides win over the environment
        data = _merge(data, overrides)
    data["paths"] = _resolve_paths(data["paths"])
    if os.getenv("OBSERVER_FAKE_MODELS", "").lower() in ("1", "true", "yes"):
        data["models"]["fake"] = True
    if os.getenv("OBSERVER_DEVICE"):
        data["runs"]["device"] = os.getenv("OBSERVER_DEVICE")
    return _wrap(data)
