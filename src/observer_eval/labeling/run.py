"""The labeling run (masterplan 2.3; brief step 5), used by labeling/llm_labeler.py on Databricks.

One call per visit: the fixed instructions, the visit's rows from every used table as raw CSV (concept names
next to concept IDs, survey question text and answer labels, labs windowed: the same table preparation the models'
document builder uses), the full transcript, and the topics by their clinical wording only. Answers are cached
per visit; an answer that is cut short, is not valid JSON or misses a topic is retried; if any visit still fails,
the label file is not written. Prints counts only.
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from observer_eval.infra.cache import atomic_write_json

LAB_NOTE = ("The labs table holds this patient's lab results ordered from 365 days before to 30 days after the "
            "visit date, the most recent result per test.")


def topics_from_queries(queries) -> list[tuple[str, str]]:
    """[(topic_id, clinical wording)] in file order."""
    return [(q.topic_id, q.text) for q in queries if q.wording == "clinical"]


def build_payload(builder, vid: int, transcript: pd.DataFrame | None) -> str:
    parts = []
    for table, df in builder.visit_tables(vid).items():
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        parts.append(f"### Table: {table}\n" + (LAB_NOTE + "\n" if table == builder.t.labs.table else "")
                     + buf.getvalue())
    if transcript is not None and len(transcript):
        buf = io.StringIO()
        transcript.to_csv(buf, index=False)
        parts.append("### Transcript\n" + buf.getvalue())
    return "\n".join(parts)


def make_prompt(instructions: str, payload: str, topics) -> str:
    topic_lines = "\n".join(f"{tid}: {text}" for tid, text in topics)
    return (f"{instructions.strip()}\n\n## Topics\n{topic_lines}\n\n## Visit data\n{payload}\n\n"
            "Answer with one JSON object mapping every topic ID to 1, 0 or -1, and nothing else.")


def parse_answer(text: str, topic_ids) -> dict | None:
    """{topic: label} if the answer is a complete, valid JSON object; else None (to retry)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return None
    out = {}
    for t in topic_ids:
        v = obj.get(t)
        try:
            v = int(v)
        except (TypeError, ValueError):
            return None
        if v not in (1, 0, -1):
            return None
        out[t] = v
    return out


class FakeModel:
    """DRY_RUN: valid JSON with deterministic labels; no data leaves the machine."""

    def __init__(self, topic_ids):
        self.topic_ids = list(topic_ids)

    def __call__(self, prompt: str):
        import hashlib
        h = int(hashlib.sha1(prompt[-400:].encode()).hexdigest()[:8], 16) % 97
        labels = {t: [1, 0, 0, -1][(h + i) % 4] for i, t in enumerate(self.topic_ids)}
        return json.dumps(labels), {"input_tokens": len(prompt.split()), "output_tokens": 5 * len(labels)}


class DatabricksModel:
    """Calls the model-serving endpoint with default sampling settings; returns (text, usage)."""

    def __init__(self, endpoint: str, max_tokens: int | None = None):
        import mlflow.deployments
        self.client = mlflow.deployments.get_deploy_client("databricks")
        self.endpoint, self.max_tokens = endpoint, max_tokens

    def __call__(self, prompt: str):
        inputs = {"messages": [{"role": "user", "content": prompt}]}
        if self.max_tokens:
            inputs["max_tokens"] = int(self.max_tokens)
        r = self.client.predict(endpoint=self.endpoint, inputs=inputs)
        choice = r["choices"][0]
        text = choice["message"]["content"]
        if isinstance(text, list):
            text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
        usage = r.get("usage") or {}
        if choice.get("finish_reason") in ("length", "max_tokens"):
            text = ""
        return text, {"input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens")}


def label_visits(builder, transcripts: dict, queries, instructions: str, model, cache_dir: Path, out_dir: Path,
                 visits=None, max_retries: int = 3, label_file="query_visit_labels.csv",
                 usage_file="llm_label_usage.json", log=print) -> dict:
    topics = topics_from_queries(queries)
    tids = [t for t, _ in topics]
    visits = sorted(visits or builder.visit_ids)
    cache_dir, out_dir = Path(cache_dir), Path(out_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    answers, usage, failed, retries = {}, {}, [], 0
    for vid in visits:
        cp = cache_dir / f"visit_{vid}.json"
        if cp.exists():
            data = json.loads(cp.read_text())
            answers[vid], usage[str(vid)] = data["labels"], data["usage"]
            continue
        prompt = make_prompt(instructions, build_payload(builder, vid, transcripts.get(vid)), topics)
        got = None
        for attempt in range(max_retries + 1):
            text, u = model(prompt)
            got = parse_answer(text, tids)
            if got is not None:
                break
            retries += 1
        if got is None:
            failed.append(vid)
            continue
        answers[vid], usage[str(vid)] = got, u
        atomic_write_json(cp, {"labels": got, "usage": u})
    log(f"visits labeled: {len(answers)} of {len(visits)}; retries: {retries}; failed: {len(failed)}")
    if failed:
        log(f"label file NOT written: visits failed after {max_retries} retries: {failed}")
        return {"ok": False, "failed": failed}
    rows = []
    for q in queries:
        rows.append([q.query_id] + [answers[v][q.topic_id] for v in visits])
    df = pd.DataFrame(rows, columns=["query_id"] + [f"visit_{v}" for v in visits])
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / label_file, index=False)
    atomic_write_json(out_dir / usage_file, usage)
    vals = df.drop(columns="query_id").to_numpy().ravel()
    log(f"labels: 1 = {int((vals == 1).sum())}, 0 = {int((vals == 0).sum())}, -1 = {int((vals == -1).sum())}")
    return {"ok": True, "n_visits": len(visits)}


def repeat_visits(all_visits, n: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    vs = sorted(all_visits)
    return sorted(int(v) for v in rng.choice(vs, size=min(n, len(vs)), replace=False))
