# Databricks notebook source
# MAGIC %md # LLM relevance labels: queries × visits
# MAGIC
# MAGIC Set the four paths in the widgets at the top of the notebook (see the next cell), then Run all.
# MAGIC
# MAGIC This file is the repo copy of the labeling notebook (masterplan section 2.3). Open it from the repo's Databricks Git folder
# MAGIC (it is in Databricks source format): it imports the data-dictionary step from the repo's `src/` folder, so the labeler
# MAGIC and the retrieval models label survey answers with the same code.
# MAGIC
# MAGIC For each of the first 104 visits, the notebook sends **one call** to the model containing the task instructions,
# MAGIC everything known about the visit (every matching row from the CSVs in the tables folder, the patient's recent labs, plus the visit's transcript),
# MAGIC and the list of queries. The model returns JSON with a label for every query:
# MAGIC
# MAGIC - `1` = relevant, `0` = not relevant, `-1` = unsure
# MAGIC
# MAGIC The output is one CSV: one row per query, with all the columns from your queries CSV, followed by one column per visit
# MAGIC (`visit_<id>`) holding the label.
# MAGIC
# MAGIC **Label by topic (default):** all wordings of a topic (clinical, lay, long sentence, shorthand, misspelling) share
# MAGIC the same relevant visits, so the model labels each topic once using its clinical wording, and the label is copied to
# MAGIC all of that topic's wordings. This keeps the five wordings consistent and makes each call 40 items instead of 200.
# MAGIC Set `LABEL_BY_TOPIC = False` to label every query separately.
# MAGIC
# MAGIC **Labs:** `labs.csv` holds each patient's whole lab history and has no `visit_occurrence_id`, only `person_id`. Each visit
# MAGIC gets that patient's labs ordered from 365 days before to 30 days after the visit date, keeping only the most recent
# MAGIC result per test (procedure + component). A lab can count for more than one visit of the same patient.
# MAGIC The evaluation corpus links labs the same way, so the labeler and the retrieval models see the same data.
# MAGIC
# MAGIC **Concept names:** `concept.csv` is a lookup table, not visit data. Every `*_concept_id` column in the rows sent
# MAGIC (diagnoses, person, provider) gets a `*_concept_name` column next to it, e.g. the official ICD-10-CM name of each
# MAGIC diagnosis. The 100,000-row table itself is not sent.
# MAGIC
# MAGIC **Data dictionary:** each coded column is sent with its answer label (e.g. `visit_source_id: 1 (clinic)`), and each
# MAGIC survey column's header carries its question text, e.g. `visit_related_2 (During your most recent visit, did your provider
# MAGIC listen carefully to you?)`. Checkbox columns read `1 (selected)` / `0 (not selected)`. The labels come from
# MAGIC `observer_data_dic_tables_and_cols.xlsx` through `observer_eval.io.dictionary.apply_labels`, the same function the
# MAGIC retrieval models' document builder uses (masterplan 2.1 parity rule). Bare ID columns and concept columns are unchanged.
# MAGIC
# MAGIC **Tables:** every table in the tables folder is sent except `audit_logs.csv` (very long; record-access events with staff
# MAGIC IDs) and `observation.csv` (only the visit's media file types and paths).
# MAGIC
# MAGIC **Before you run this on real data:** transcripts and visit tables are patient data. Only send them to an endpoint
# MAGIC the lab and Penn IT have approved for this data.

# COMMAND ----------

# MAGIC %pip install openai openpyxl pyyaml
# MAGIC %restart_python

# COMMAND ----------

# ============ SET THE FOUR PATHS IN THE WIDGETS ============
# The paths go in the boxes at the top of the notebook, not in this file, so no personal workspace path is ever
# committed. Upload data/queries_original.csv, the tables, the transcripts and the data dictionary to approved
# workspace storage first (not the Git folder).
# The label file and cache are written next to the queries CSV.
dbutils.widgets.text("QUERIES_CSV", "", "1. queries CSV (data/queries_original.csv, 215 queries)")   # needs query_id and query (topic_id to label by topic)
dbutils.widgets.text("TABLES_DIR", "", "2. tables folder")                               # the EHR/study CSVs (visit_occurrence.csv, note.csv, ...)
dbutils.widgets.text("TRANS_DIR", "", "3. transcripts folder")                           # one file per visit, named <visit_occurrence_id>.csv
dbutils.widgets.text("DICTIONARY_PATH", "", "4. data dictionary (.xlsx)")                # observer_data_dic_tables_and_cols.xlsx
dbutils.widgets.text("REPO_DIR", "", "5. repo folder (only if not found automatically)")  # the Git folder holding src/observer_eval
QUERIES_CSV = dbutils.widgets.get("QUERIES_CSV").strip()
TABLES_DIR  = dbutils.widgets.get("TABLES_DIR").strip()
TRANS_DIR   = dbutils.widgets.get("TRANS_DIR").strip()
DICTIONARY_PATH = dbutils.widgets.get("DICTIONARY_PATH").strip()
REPO_DIR    = dbutils.widgets.get("REPO_DIR").strip()
assert QUERIES_CSV and TABLES_DIR and TRANS_DIR and DICTIONARY_PATH, \
    "fill in the four paths in the widgets at the top, then Run all"
# ============================================================

# COMMAND ----------

import json, os, glob
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import openai
from openai import OpenAI
try:
    import mlflow
    mlflow.autolog(disable=True)          # stop Databricks from tracing every call (noisy warnings, and traces would hold patient data)
    mlflow.openai.autolog(disable=True)
except Exception:
    pass

# ---------- optional settings (defaults are fine) ----------
N_VISITS       = 104     # label the first N visits (sorted by visit_occurrence_id) that have a transcript
LABEL_BY_TOPIC = True    # label each topic once and copy the label to all its wordings (needs a topic_id column)
TOPICS_CSV     = None    # optional path to topics.csv: gives the model each topic's relevance rules
EXCLUDE_TABLES = {"audit_logs.csv", "observation.csv"}   # record-access events and the media file index: no
                                                          # evidence about the visit (protocol 2.1); all other tables, all columns
CONCEPT_CSV    = "concept.csv"        # lookup: adds a *_concept_name column next to every *_concept_id column
LABS_CSV       = "labs.csv"   # keyed by person_id; each visit gets the patient's recent labs (see the loading cell)
LAB_DAYS_BEFORE = 365         # labs ordered up to this many days before the visit...
LAB_DAYS_AFTER  = 30          # ...or up to this many days after it
LAB_LATEST_PER_TEST = True    # keep only the most recent result per test (procedure + component) in that window
PILOT_N        = None    # e.g. 3 to try a few visits first; None = all N_VISITS
REPEAT_RUN     = False   # True = relabel REPEAT_N visits (drawn with REPEAT_SEED) into separate files, to measure
REPEAT_N       = 10      #        how often the labels repeat (protocol 7.5); run only after the main run is done
REPEAT_SEED    = 5980
MODEL          = "system.ai.claude-opus-5-5"
MAX_WORKERS    = 4
MAX_TOKENS     = 16000   # Opus 5.5 always thinks; thinking counts toward this
RETRIES        = 2       # extra attempts per visit if the JSON comes back incomplete

OUT_DIR   = os.path.dirname(QUERIES_CSV)
OUT_CSV   = f"{OUT_DIR}/query_visit_labels.csv" if not REPEAT_RUN else f"{OUT_DIR}/query_visit_labels_repeat.csv"
CACHE_DIR = f"{OUT_DIR}/llm_label_cache" if not REPEAT_RUN else f"{OUT_DIR}/llm_label_cache_repeat"   # repeat: own empty folder, nothing reused
USAGE_JSON = f"{OUT_DIR}/llm_label_usage.json" if not REPEAT_RUN else f"{OUT_DIR}/llm_label_usage_repeat.json"  # input-size check (protocol 2.3): token counts only

# ---------- Databricks-served model (OpenAI-style API) ----------
DATABRICKS_TOKEN = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
try:
    BASE_URL = f"https://{spark.conf.get('spark.databricks.workspaceUrl')}/serving-endpoints"
except Exception:
    BASE_URL = "https://<your-workspace-host>/serving-endpoints"   # paste the same base_url as your working endpoint snippet

client = OpenAI(api_key=DATABRICKS_TOKEN, base_url=BASE_URL)

for p in (QUERIES_CSV, TABLES_DIR, TRANS_DIR, DICTIONARY_PATH):
    assert os.path.exists(p), f"not found: {p}"
if TOPICS_CSV:
    assert os.path.exists(TOPICS_CSV), f"not found: {TOPICS_CSV}"
os.makedirs(CACHE_DIR, exist_ok=True)
print("model endpoint:", BASE_URL)

# ---------- data dictionary: the repo's own code, so the labeler and the models write the same labels ----------
import sys
from pathlib import Path
_cands = [Path(REPO_DIR)] if REPO_DIR else []
_cands += [Path(os.getcwd()).resolve(), *Path(os.getcwd()).resolve().parents]
REPO = next((c for c in _cands if (c / "src" / "observer_eval" / "io" / "dictionary.py").exists()), None)
assert REPO is not None, ("repo not found: open this notebook from the repo's Git folder, or put the folder that holds "
                          "src/observer_eval in widget 5")
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
from observer_eval.config import load_config
from observer_eval.io.dictionary import Renderer, apply_labels, load_dictionary
_cfg = load_config(overrides={"paths": {"dictionary": DICTIONARY_PATH}})
RENDERER = Renderer(load_dictionary(_cfg), _cfg.tables.survey_tables)
BARE_IDS = list(_cfg.tables.bare_ids)
print(f"data dictionary: {len(RENDERER.dictionary)} columns described; repo {REPO.name}")

def with_labels(name, df):
    """The dictionary step (masterplan 2.1): answer labels next to codes, question text in survey headers."""
    return apply_labels(RENDERER, os.path.splitext(name)[0], df, BARE_IDS)

# COMMAND ----------

def to_id(x):
    try: return int(float(x))
    except (TypeError, ValueError): return None

# ---------- queries ----------
queries = pd.read_csv(QUERIES_CSV, dtype=str).fillna("")
assert {"query_id", "query"} <= set(queries.columns), "queries CSV needs query_id and query columns"
assert queries["query_id"].is_unique, "query_id must be unique"
_exp = _cfg.get("expected") or {}   # the study's sizes (config/config.yaml): refuse e.g. the 20-query test fixture
if _exp.get("n_queries") is not None:
    assert len(queries) == int(_exp["n_queries"]), (
        f"{len(queries)} queries in QUERIES_CSV, expected {_exp['n_queries']}: upload the repo's "
        "data/queries_original.csv, not the test fixture")
if _exp.get("n_topics") is not None and "topic_id" in queries.columns:
    assert queries["topic_id"].nunique() == int(_exp["n_topics"]), (
        f"{queries['topic_id'].nunique()} topics in QUERIES_CSV, expected {_exp['n_topics']}")
if LABEL_BY_TOPIC:
    assert "topic_id" in queries.columns, "LABEL_BY_TOPIC needs a topic_id column (or set LABEL_BY_TOPIC = False)"
    # one item per topic, using its clinical wording when there is one
    is_clinical = queries["wording"].eq("clinical") if "wording" in queries.columns else False
    reps = queries.assign(_rank=~is_clinical).sort_values(["topic_id", "_rank"]).drop_duplicates("topic_id")
    ITEMS = dict(zip(reps["topic_id"], reps["query"]))           # item id -> text the model sees
    ITEM_TOPIC = {k: k for k in ITEMS}
else:
    ITEMS = dict(zip(queries["query_id"], queries["query"]))
    ITEM_TOPIC = dict(zip(queries["query_id"], queries.get("topic_id", queries["query_id"])))

# optional relevance rules from topics.csv
RULES = {}
if TOPICS_CSV:
    topics = pd.read_csv(TOPICS_CSV, dtype=str).fillna("")
    for r in topics.itertuples():
        RULES[r.topic_id] = {k: getattr(r, k, "") for k in ("description", "relevant_2", "relevant_1", "relevant_0")}

def item_block():
    lines = []
    for item_id, text in ITEMS.items():
        lines.append(f"{item_id}\t{text}")
        rule = RULES.get(ITEM_TOPIC.get(item_id))
        if rule:
            if rule["description"]: lines.append(f"    need: {rule['description']}")
            if rule["relevant_2"]:  lines.append(f"    label 1 if: {rule['relevant_2']}")
            if rule["relevant_1"]:  lines.append(f"    borderline (label -1 unless clearly relevant): {rule['relevant_1']}")
            if rule["relevant_0"]:  lines.append(f"    label 0 if: {rule['relevant_0']}")
    return "\n".join(lines)
ITEM_BLOCK = item_block()

# ---------- concept: a lookup, so every *_concept_id gets a readable *_concept_name next to it ----------
CONCEPT_NAMES = {}
if os.path.exists(f"{TABLES_DIR}/{CONCEPT_CSV}"):
    _c = pd.read_csv(f"{TABLES_DIR}/{CONCEPT_CSV}", dtype=str, usecols=["concept_id", "concept_name"]).fillna("")
    CONCEPT_NAMES = dict(zip(_c["concept_id"].str.strip(), _c["concept_name"]))
    del _c
    print(f"{CONCEPT_CSV}: {len(CONCEPT_NAMES)} concepts, used as a lookup")
else:
    print(f"note: no {CONCEPT_CSV} in the tables folder; concept IDs are sent without names")

def add_concept_names(df):
    """Insert <col>_name (e.g. condition_concept_id -> condition_concept_name) right after each *_concept_id column."""
    if not CONCEPT_NAMES:
        return df
    for col in [c for c in df.columns if c.endswith("concept_id")]:
        names = df[col].map(lambda v: CONCEPT_NAMES.get(str(v).strip(), ""))
        df.insert(df.columns.get_loc(col) + 1, col[:-len("_id")] + "_name", names)
    return df

# ---------- tables: load once, group rows by visit id ----------
KEY_OVERRIDES = {"visit_occurrence.csv": "id"}
tables = {}
for path in sorted(glob.glob(f"{TABLES_DIR}/*.csv")):
    name = os.path.basename(path)
    if name in EXCLUDE_TABLES or name in ("person.csv", "provider.csv", LABS_CSV, CONCEPT_CSV):
        continue
    key = KEY_OVERRIDES.get(name, "visit_occurrence_id")
    df = with_labels(name, add_concept_names(pd.read_csv(path, dtype=str).fillna("")))
    if key not in df.columns:
        print(f"skip {name}: no '{key}' column"); continue
    df["_vid"] = df[key].map(to_id)
    tables[name] = {vid: g.drop(columns="_vid") for vid, g in df.groupby("_vid")}

def load_by_id(name):
    path = f"{TABLES_DIR}/{name}"
    if not os.path.exists(path): return None
    df = with_labels(name, add_concept_names(pd.read_csv(path, dtype=str).fillna("")))
    df.index = df["id"].map(to_id)
    return df
persons, providers = load_by_id("person.csv"), load_by_id("provider.csv")   # joined through visit_occurrence

# ---------- labs: keyed by person_id, so link each lab to that patient's nearest visit ----------
def as_day(col):
    """Calendar dates; the two tables write dates differently (one with a time zone), so keep the day only."""
    try:
        d = pd.to_datetime(col, errors="coerce", utc=True, format="mixed")   # pandas >= 2.0
    except (TypeError, ValueError):
        d = pd.to_datetime(col, errors="coerce", utc=True)                   # older pandas on some runtimes
    return d.dt.tz_localize(None).dt.normalize()

def link_labs():
    """{visit id: lab rows}: the patient's labs ordered LAB_DAYS_BEFORE before to LAB_DAYS_AFTER after the visit date."""
    path = f"{TABLES_DIR}/{LABS_CSV}"
    if not os.path.exists(path):
        print(f"note: no {LABS_CSV} in the tables folder; labs not sent"); return {}
    labs = pd.read_csv(path, dtype=str).fillna("")
    labs = labs.drop(columns=[c for c in ("person_display_id",) if c in labs.columns])   # not part of the export
    cols = list(labs.columns)
    labs = labs.assign(_pid=labs["person_id"].map(to_id), _odate=as_day(labs["ordering_date_shifted"]),
                       _row=range(len(labs)))
    vo = pd.read_csv(f"{TABLES_DIR}/visit_occurrence.csv", dtype=str).fillna("")
    vo = vo.assign(_vid=vo["id"].map(to_id), _pid=vo["person_id"].map(to_id),
                   _vdate=as_day(vo["visit_start_date"]))
    vo = vo[vo["_vid"].isin(VISITS)]
    m = vo[["_vid", "_pid", "_vdate"]].merge(labs, on="_pid")
    gap = (m["_odate"] - m["_vdate"]).dt.days
    m = m[gap.between(-LAB_DAYS_BEFORE, LAB_DAYS_AFTER)]      # rows with a missing date fall out here
    if LAB_LATEST_PER_TEST:
        m = (m.sort_values(["_vid", "_odate", "_row"])
              .drop_duplicates(["_vid", "procedure_name", "comp_result_name"], keep="last"))
    m = m.sort_values(["_vid", "_odate", "_row"])
    no_date = int(vo["_vdate"].isna().sum())
    print(f"labs: {len(labs)} rows in {LABS_CSV}; window -{LAB_DAYS_BEFORE}..+{LAB_DAYS_AFTER} days"
          f"{', latest per test' if LAB_LATEST_PER_TEST else ''} -> {len(m)} rows sent, "
          f"{m['_vid'].nunique()} of {len(vo)} visits have labs"
          + (f"; {no_date} visits have no date, so no labs" if no_date else ""))
    return {int(vid): with_labels(LABS_CSV, g[cols]) for vid, g in m.groupby("_vid")}


# ---------- transcripts: file name is the visit_occurrence_id ----------
transcript_files = {}
for p in sorted(glob.glob(f"{TRANS_DIR}/*.xlsx")) + sorted(glob.glob(f"{TRANS_DIR}/*.csv")):   # .csv wins if both exist
    vid = to_id(os.path.splitext(os.path.basename(p))[0])
    if vid is not None:
        transcript_files[vid] = p

VISITS = sorted(transcript_files)[:N_VISITS]
if len(VISITS) < N_VISITS:
    print(f"note: only {len(VISITS)} visits have a transcript")

lab_rows = link_labs()
if lab_rows:
    tables[LABS_CSV] = lab_rows       # visit_context sends it like any other table
print(f"{len(queries)} queries -> {len(ITEMS)} items per call ({'by topic' if LABEL_BY_TOPIC else 'by query'}), "
      f"{len(VISITS)} visits (ids {VISITS[0]}-{VISITS[-1]}), tables: {list(tables)}")

# COMMAND ----------

def read_transcript(path):
    with open(path, "rb") as fh:
        is_xlsx = fh.read(2) == b"PK"            # some .csv files are really .xlsx
    t = (pd.read_excel if is_xlsx else pd.read_csv)(path, dtype=str).fillna("")
    if "Transcript" not in t.columns:
        raise RuntimeError(f"{path} has no 'Transcript' column")
    return t

def visit_context(vid):
    parts = []
    for name, by_vid in tables.items():
        rows = by_vid.get(vid)
        body = rows.to_csv(index=False) if rows is not None and len(rows) else "(no rows for this visit)"
        parts.append(f'<table name="{name}">\n{body}</table>')
    vrow = tables.get("visit_occurrence.csv", {}).get(vid)
    if vrow is not None and len(vrow):
        pid, prov = to_id(vrow["person_id"].iloc[0]), to_id(vrow["provider_id"].iloc[0])
        if persons is not None and pid in persons.index:
            parts.append(f'<table name="person.csv">\n{persons.loc[[pid]].to_csv(index=False)}</table>')
        if providers is not None and prov in providers.index:
            parts.append(f'<table name="provider.csv">\n{providers.loc[[prov]].to_csv(index=False)}</table>')
    parts.append(f"<transcript>\n{read_transcript(transcript_files[vid]).to_csv(index=False)}</transcript>")
    return "\n\n".join(parts)

INSTRUCTIONS = """
You label clinical visits for a retrieval benchmark.

You'll get one visit's structured records (OMOP-style tables), its clinician note if there is one, and its visit
transcript (one row per speaker turn), followed by a list of queries. The labs.csv rows are the patient's lab orders and
results from the year before to 30 days after this visit (latest result per test); each has its order date. For EVERY query, decide whether this visit is
relevant to it:
- 1: the transcript, note or records clearly show the visit matches the query.
- 0: the visit does not match (the topic is absent, or the visit shows the opposite).
- -1: unsure; the available data can't settle it. Use this rather than guessing.

Read carefully for:
- negation and denials ("denies chest pain" does not match "reported chest pain", and vice versa)
- who it applies to (the patient vs. a family member)
- timing ("used to", "stopped", "since the last visit", "years ago")
- lay wording, abbreviations and misspellings, which mean the same as the clinical terms
A structured code alone is not enough for 1 when the query is about what was said in the visit.

Return JSON only: {"labels": [{"id": "<query id>", "label": 1 | 0 | -1}, ...]} with exactly one entry for every
query id listed. No prose, no code fences."""

IDS = list(ITEMS)
SCHEMA = {"type": "json_schema", "json_schema": {"name": "visit_labels", "strict": True, "schema": {
    "type": "object",
    "properties": {"labels": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string", "enum": IDS},
                       "label": {"type": "integer", "enum": [1, 0, -1]}},
        "required": ["id", "label"], "additionalProperties": False}}},
    "required": ["labels"], "additionalProperties": False}}}
USE_SCHEMA = False  # this Databricks Claude endpoint rejects structured output; the prompt asks for JSON instead

def call_model(vid, context):
    global USE_SCHEMA
    kwargs = dict(model=MODEL, max_tokens=MAX_TOKENS, messages=[
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": f"Visit {vid}:\n\n{context}\n\nQueries (id, text):\n{ITEM_BLOCK}"}])
    if USE_SCHEMA:
        try:
            return client.chat.completions.create(response_format=SCHEMA, **kwargs)
        except openai.BadRequestError as e:
            print(f"endpoint rejected the JSON schema, continuing without it: {e}")
            USE_SCHEMA = False
    return client.chat.completions.create(**kwargs)

def parse(resp, vid):
    choice = resp.choices[0]
    if choice.finish_reason != "stop":
        raise RuntimeError(f"visit {vid}: finish_reason={choice.finish_reason}")
    content = choice.message.content
    if isinstance(content, list):                # thinking models can return [reasoning part, text part]
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    text = (content or "").strip()
    data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    labels = {}
    for e in data["labels"]:
        if e["id"] in ITEMS and int(e["label"]) in (1, 0, -1):
            labels.setdefault(e["id"], int(e["label"]))
    return labels

def label_visit(vid):
    cache = f"{CACHE_DIR}/{vid}.json"
    if os.path.exists(cache):
        return json.load(open(cache))
    context = visit_context(vid)
    for attempt in range(1 + RETRIES):
        resp = call_model(vid, context)
        labels = parse(resp, vid)
        missing = set(IDS) - set(labels)
        if not missing:
            usage = getattr(resp, "usage", None)   # the endpoint's token counts, for the input-size check
            pt, ct = getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None)
            json.dump({"prompt_tokens": pt, "completion_tokens": ct,      # the endpoint's names...
                       "input_tokens": pt, "output_tokens": ct},          # ...and the names the pipeline reads
                      open(f"{CACHE_DIR}/{vid}.usage.json", "w"))
            json.dump(labels, open(cache, "w"))  # cached only when complete
            return labels
    raise RuntimeError(f"visit {vid}: still missing {len(missing)} labels after {1 + RETRIES} attempts")

# COMMAND ----------

from collections import Counter
run_visits = VISITS[:PILOT_N] if PILOT_N else VISITS
if REPEAT_RUN:                                 # a fixed random draw, chosen before seeing any labels
    import random
    run_visits = sorted(random.Random(REPEAT_SEED).sample(VISITS, REPEAT_N))
    print("repeat run on visits:", run_visits)
results, failures = {}, {}
with ThreadPoolExecutor(MAX_WORKERS) as pool:
    futures = {pool.submit(label_visit, v): v for v in run_visits}
    for f in as_completed(futures):
        v = futures[f]
        try:
            results[v] = f.result()
        except Exception as e:
            failures[v] = repr(e)
print(f"labeled {len(results)} visits, failed {len(failures)}")
for v, e in sorted(failures.items()): print("FAILED", v, e[:300])
if failures:                                   # one line per kind of error, so the cause is easy to see
    kinds = Counter(e.split("(")[0] + ": " + e[:120] for e in failures.values())
    print("\nfailure reasons (count: first 120 characters):")
    for k, n in kinds.most_common(5): print(f"  {n:3d}  {k}")
    print("\nRerun this cell to retry: finished visits are cached and are not sent again.")

# COMMAND ----------

# ---------- one row per query: all queries CSV columns, then one column per visit ----------
missing_visits = [v for v in run_visits if v not in results]
if not results or missing_visits:              # never write a label file with missing visits
    raise RuntimeError(f"{len(missing_visits)} of {len(run_visits)} visits have no labels; "
                       "fix the error printed by the cell above and rerun it before writing the CSV")
item_of = queries["topic_id"] if LABEL_BY_TOPIC else queries["query_id"]
visit_cols = pd.DataFrame({f"visit_{v}": [results[v][i] for i in item_of] for v in sorted(results)}, index=queries.index)
out = pd.concat([queries, visit_cols], axis=1)
out.to_csv(OUT_CSV, index=False)
print("wrote", OUT_CSV, out.shape)
print(f"dictionary step: {RENDERER.unmapped_codes} coded values had no label in the dictionary; "
      f"{len(RENDERER.undescribed_columns)} survey columns are not described (written as they stand)")

# input-size check (protocol 2.3): the endpoint's input token count per call; visit IDs and numbers only
usage = {v: json.load(open(f"{CACHE_DIR}/{v}.usage.json")) for v in run_visits
         if os.path.exists(f"{CACHE_DIR}/{v}.usage.json")}
json.dump({str(v): u for v, u in sorted(usage.items())}, open(USAGE_JSON, "w"), indent=1)
tokens = sorted((u["prompt_tokens"], v) for v, u in usage.items() if u.get("prompt_tokens") is not None)
if tokens:
    print(f"input tokens per call: largest {tokens[-1][0]} (visit {tokens[-1][1]}), "
          f"median {tokens[len(tokens) // 2][0]}, over {len(tokens)} calls -> record the largest in masterplan 2.3")
print(f"{len(run_visits) - len(tokens)} visits have no token count (e.g. labeled from an older cache)"
      f"; wrote {USAGE_JSON}")

# quick check: topics/queries with fewer than 5 relevant visits
vcols = [c for c in out.columns if c.startswith("visit_")]
summary = out.assign(n_relevant=(out[vcols] == 1).sum(axis=1), n_unsure=(out[vcols] == -1).sum(axis=1))
group = "topic_id" if LABEL_BY_TOPIC else "query_id"
per_item = summary.groupby(group)[["n_relevant", "n_unsure"]].first().sort_values("n_relevant")
print("\nfewer than 5 relevant visits:")
display(per_item[per_item["n_relevant"] < 5])
display(out.head())
