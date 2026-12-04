# Databricks notebook source
# MAGIC %md
# MAGIC # LLM labeling run (masterplan 2.3)
# MAGIC One call per visit to the approved endpoint; answers cached per visit; the label file is written only if every
# MAGIC visit succeeds. Set the widgets, run all cells. `DRY_RUN = True` uses a fake model (nothing is sent).
# MAGIC Prints counts only. See labeling/README.md.

# COMMAND ----------

import os
import sys
from pathlib import Path

REPO = Path(os.getcwd()).resolve()
while REPO != REPO.parent and not (REPO / "src" / "observer_eval").exists():
    REPO = REPO.parent
sys.path.insert(0, str(REPO / "src"))

DEFAULTS = {"TABLES_DIR": "", "TRANSCRIPTS_DIR": "", "DICTIONARY_PATH": "", "QUERIES_CSV": "data/queries_original.csv",
            "TOPICS_CSV": "None", "OUT_DIR": "data/labels", "CACHE_DIR": "llm_label_cache",
            "ENDPOINT": "system.ai.claude-opus-5-5", "REPEAT_RUN": "False", "REPEAT_N": "10", "REPEAT_SEED": "5980",
            "MAX_RETRIES": "3", "CONCURRENCY": "1", "MAX_TOKENS": "4096", "DRY_RUN": "False"}
try:
    for k, v in DEFAULTS.items():
        dbutils.widgets.text(k, v)  # noqa: F821 - defined on Databricks
    W = {k: dbutils.widgets.get(k) for k in DEFAULTS}  # noqa: F821
except NameError:                                      # local dry run: environment variables or the defaults
    W = {k: os.getenv(k, v) for k, v in DEFAULTS.items()}

# COMMAND ----------

from observer_eval.config import load_config
from observer_eval.corpus.document_builder import CorpusBuilder
from observer_eval.io.dictionary import load_dictionary
from observer_eval.io.queries import load_queries
from observer_eval.io.tables import load_tables
from observer_eval.io.transcripts import load_transcripts
from observer_eval.labeling.run import (DatabricksModel, FakeModel, label_visits, repeat_visits,
                                        topics_from_queries)

paths = {}
if W["TABLES_DIR"]:
    paths["tables_dir"] = W["TABLES_DIR"]
if W["TRANSCRIPTS_DIR"]:
    paths["transcripts_dir"] = W["TRANSCRIPTS_DIR"]
if W["DICTIONARY_PATH"]:
    paths["dictionary"] = W["DICTIONARY_PATH"]
if W["QUERIES_CSV"]:
    paths["queries"] = W["QUERIES_CSV"]
cfg = load_config(overrides={"paths": paths} if paths else None)
assert W["TOPICS_CSV"] in ("", "None"), "TOPICS_CSV must be None: the model gets only each topic's clinical wording"
tables = load_tables(cfg)
transcripts, _ = load_transcripts(cfg)
builder = CorpusBuilder(cfg, tables, transcripts, load_dictionary(cfg))
queries = load_queries(cfg)
print(f"visits: {len(builder.visit_ids)}; topics: {len(topics_from_queries(queries))}")

# COMMAND ----------

instructions = (REPO / "labeling" / "instructions.md").read_text(encoding="utf-8")
dry = W["DRY_RUN"].lower() == "true"
model = FakeModel([t for t, _ in topics_from_queries(queries)]) if dry else \
    DatabricksModel(W["ENDPOINT"], int(W["MAX_TOKENS"]) if W["MAX_TOKENS"] else None)
repeat = W["REPEAT_RUN"].lower() == "true"
cache = Path(W["CACHE_DIR"] + ("_repeat" if repeat else ""))
if not repeat and cache.exists() and any(cache.iterdir()):
    print(f"NOTE: {cache} is not empty; a real run must start from an empty cache folder")
visits = repeat_visits(builder.visit_ids, int(W["REPEAT_N"]), int(W["REPEAT_SEED"])) if repeat else None
res = label_visits(builder, transcripts, queries, instructions, model, cache, Path(W["OUT_DIR"]), visits=visits,
                   max_retries=int(W["MAX_RETRIES"]),
                   label_file="query_visit_labels_repeat.csv" if repeat else "query_visit_labels.csv",
                   usage_file="llm_label_usage_repeat.json" if repeat else "llm_label_usage.json")
print(res)
