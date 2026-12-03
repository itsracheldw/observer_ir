# Running everything on a Mac (for Rachel)

This runs the whole system on an Apple Silicon Mac (M1–M4) with the newest work (branch `advanced-agent` on
`trishar01/observer_ir`): the site, every evaluation, including **performance by query category**, and the switch to a
Databricks-hosted Claude or GPT model. Commands go in **Terminal**, one block at a time, from the repository folder.

| Part | Time |
|---|---|
| Setup | about 30 minutes, once |
| Vocabularies and the search index | about 20 minutes, once |
| Evaluations | from minutes up to a few hours for the full suite |

**Privacy, as always:**
- The data stays on the Mac (`data/Tables/` is never committed).
- Only `results/*.md` and `results/*.png` are pushed: numbers and visit IDs only.
- Remote models (Databricks, Claude) only with the lab's approval: see section 7.

## 0. The final full run: one command covers everything (3 Dec)

This run is the source of truth for the technical report and the deck. Every fix from earlier runs is in
(cross-encoder padding crash, re-ranker feature/depth sweep, planted-identifier red-team probe). It scores
**five systems** on the 80 test queries: BM25, rule-based, Qwen + re-ranker, + cross-encoder, and **+ Claude**
(Claude grades the re-ranker's top 20 redacted passages), plus every other step. After each step the reports are
committed and pushed, so nothing is lost if the laptop sleeps or a step crashes.

1. Update the code and check the data (sections 2–4 if this is a new Mac):

```bash
cd ~/observer_ir && git checkout advanced-agent && git pull
```
```bash
source .venv/bin/activate && pip install -r requirements.txt
```
```bash
python scripts/check_setup.py
```

2. Claude through Databricks. **Only with the lab's / IRB approval** for sending redacted passages to Claude.
   Paste the token and URL from the Databricks endpoint page (never commit them, never share them in chat):

```bash
export DATABRICKS_TOKEN="paste-token-here"
```
```bash
export DATABRICKS_BASE_URL="https://<workspace>.cloud.databricks.com/serving-endpoints"
```
```bash
export OBSERVER_ALLOW_REMOTE_LLM=1 OBSERVER_MAX_COST_USD=25
```

   Without `OBSERVER_ALLOW_REMOTE_LLM=1` the run still does everything else and prints a note that Claude was
   skipped. Expected Claude cost: about $5 (capped at $25).

3. Start the run (keep the Mac plugged in; `caffeinate -i` stops it from sleeping). Ollama must be open.

```bash
caffeinate -i python scripts/gpu_suite.py --push --claude databricks:system.ai.claude-opus-5-5 --per-category 5
```

   Drop `--per-category 5` for the complete agent steps (about 3× longer). Expect several hours on an M-series Mac.

4. When it ends, the summary is `results/<date>_gpu_suite.md` and every report is already on GitHub. If a step
   failed or the run stopped, re-run only what is missing, e.g. `--only cross_encoder faithfulness` (same flags).
   If a push failed, run `git push`.

---

## 1. Install the tools (once)

```bash
xcode-select --install
```
```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```
```bash
brew install python@3.12 git
```

Install **Ollama** from ollama.com (the Mac app), open it once, then download the models:

```bash
ollama pull qwen2.5:7b
```
```bash
ollama pull qwen2.5:3b
```

The 7B model needs about 8 GB of memory. On a 16 GB Mac close other heavy apps while evaluations run.

## 2. Get the code

New clone:

```bash
git clone https://github.com/trishar01/observer_ir.git
```
```bash
cd observer_ir && git checkout advanced-agent
```

Or, in an existing clone (from after 24 Nov):

```bash
git fetch origin && git checkout advanced-agent && git pull origin advanced-agent
```

## 3. Python environment

```bash
python3.12 -m venv .venv
```
```bash
source .venv/bin/activate
```
```bash
pip install -r requirements.txt -r requirements-dense.txt matplotlib
```

- Run `source .venv/bin/activate` again in every new Terminal window.
- `requirements-dense.txt` brings the Qwen3 embeddings and the cross-encoders. They use the Mac's GPU (Metal)
  automatically.
- `matplotlib` draws the query-type chart.

## 4. Data, vocabularies, checks

1. Copy the Observer export from the Penn Box folder into `data/Tables/`: `visit_occurrence.csv`, `person.csv`,
   `note.csv`, `condition_occurrence.csv`, `drug_exposure.csv`, `procedure_occurrence.csv`, `measurement.csv`.
2. Put the transcript workbooks (`<visit number>.xlsx`) in `data/Tables/transcripts/`.

```bash
python scripts/check_setup.py
```
It should report 104 visits, the transcripts matched, "learned re-ranker matches the data", and qwen2.5:7b with tool
calling.

```bash
python scripts/update_vocab.py
```
Downloads the public drug classes, brand names and abbreviations (about 5 minutes) into `data/vocab/` (not
committed).

```bash
python scripts/warm_index.py
```
Embeds every visit once (about 10–15 minutes), so later starts take seconds.

```bash
python -m pytest -q tests
```

## 5. Run the site

```bash
OBSERVER_LLM=ollama:qwen2.5:7b uvicorn app.service:app --port 8000
```

Open **http://127.0.0.1:8000**. Ctrl+C stops it.

Questions to try (open **Details** under each answer to see the plan, the abbreviation meanings and drug names the
model used, and which visits its labels removed):

- Which diabetic patients are on insulin but not metformin?
- Then, as a follow-up: what other drugs are these patients using?
- Which DM patients with HTN are not on an ACE inhibitor?
- Compare patients on a statin with patients who are not.
- Why were statins changed or stopped across visits?
- The **Conditions** button: every diagnosis in the data.

## 6. Evaluations

Keep the Mac awake for long runs: put `caffeinate -i` in front of a command.

**First, import your label sheet** for the category query set (`data/category_queries.csv`: 200 queries, 8 categories
x 5 topic areas x 5 wordings). One row per query with a `query_id` column (Q001 ... Q200), one column per visit
(`visit_12`, `V12` or `12`), each cell 1, 0 or unsure. Check what it would keep, then write it:

```bash
python eval/import_category_labels.py ~/Downloads/category_labels.xlsx
```
```bash
python eval/import_category_labels.py ~/Downloads/category_labels.xlsx --write
```
This writes `data/golden_category.jsonl`, which every evaluation then uses. Then refit the re-ranker on it
(topic-grouped cross-validation on the 120 dev queries, test scored once):

```bash
caffeinate -i python eval/train_ranker.py --dense qwen3 --test
```

**Performance by query category.** Each system gets nDCG@10 with a 95% interval per category, per wording (clinical,
lay, long sentence, shorthand, misspelling) and per topic area, on the 80 held-out test queries, plus a chart.

```bash
python eval/query_type_eval.py
```
Retrieval systems only (about 5 minutes).

```bash
caffeinate -i python eval/query_type_eval.py --llm none ollama:qwen2.5:7b
```
The same, plus the agent without a model and with Qwen (about 1 hour), which shows "with Qwen vs without" per category.

**Cross-encoder** (MedCPT and Qwen3-Reranker on top of the learned re-ranker; dev picks, test once):

```bash
caffeinate -i python eval/cross_encoder_eval.py --models medcpt qwen3rr
```

**Everything in one command** (several hours). It includes the query categories, red team, bias, the
agent and the cross-encoder:

```bash
caffeinate -i python scripts/gpu_suite.py --model ollama:qwen2.5:7b --small ollama:qwen2.5:3b
```

Pick steps with `--only`, e.g. `--only query_types cross_encoder redteam`. Each step's log is in `logs/gpu_suite/`,
and the summary is in `results/<time>_gpu_suite.md`.

**Send the reports back:**

```bash
python scripts/check_no_notes.py
```
```bash
git add results/*.md results/*.png && git commit -m "Mac run: query categories, cross-encoder" && git push origin advanced-agent
```

Don't commit `models/ltr.json` unless Trisha asks: the `ranker` step rewrites it.

## 7. Switching to a Databricks model (in-house Claude or GPT)

The app talks to any model through one setting, `OBSERVER_LLM`. Databricks model serving speaks the OpenAI API, so
a Claude or GPT model served in Penn's Databricks workspace plugs in as `databricks:<endpoint name>`.

**What changes and what doesn't:**

| Part | With Databricks |
|---|---|
| Search, embeddings, re-ranker, all counting | **unchanged** (still on the Mac) |
| Research planner, mention labels, search agent, summaries | the Databricks model |

**What the model is sent:** the question, the conversation so far, and short passages from the visits a search
returned. Identifiers are redacted first, but this is still record text. **Only do this once the lab / IRB has
approved it.** The app refuses a remote model on real data until `OBSERVER_ALLOW_REMOTE_LLM=1` is set.

**Steps:**

1. In Databricks, open **Serving** and copy the endpoint name of the Claude or GPT model your lab may use (the names
   differ by workspace).
2. Create a token under **Settings → Developer → Access tokens**, or use the one your lab provides. Never commit it
   or paste it into a file in the repository.
3. In Terminal, set the connection. The host is the workspace URL, without a trailing slash:

```bash
export DATABRICKS_HOST="https://<your-workspace>.cloud.databricks.com"
```
```bash
export DATABRICKS_TOKEN="<token>"
```

4. Check the endpoint with made-up text (no records are sent). It tries a reply, a tool call and a JSON plan:

```bash
python scripts/check_llm.py databricks:<endpoint name>
```

5. With approval, run the site on it:

```bash
OBSERVER_ALLOW_REMOTE_LLM=1 OBSERVER_LLM=databricks:<endpoint name> uvicorn app.service:app --port 8000
```

6. Evaluate it the same way as Qwen, by giving the endpoint as the model:

```bash
OBSERVER_ALLOW_REMOTE_LLM=1 python eval/query_type_eval.py --llm none ollama:qwen2.5:7b databricks:<endpoint name>
```
```bash
OBSERVER_ALLOW_REMOTE_LLM=1 python eval/agent_eval.py --llm databricks:<endpoint name>
```

**Cost cap:** tell the app the endpoint's price per million tokens (input, output), and it stops calling the model
once `OBSERVER_MAX_COST_USD` (default $5) is spent:

```bash
export OBSERVER_PRICE_IN=3 OBSERVER_PRICE_OUT=15 OBSERVER_MAX_COST_USD=5
```

**Switch back:** leave out `OBSERVER_LLM`, or set `OBSERVER_LLM=ollama:qwen2.5:7b`. Nothing else changes.

**Other backends:**

- `claude:haiku` / `claude:sonnet` use Anthropic directly (`ANTHROPIC_API_KEY`).
- `openai:<model>` uses OpenAI directly (`OPENAI_API_KEY`).
- Both need the same approval and `OBSERVER_ALLOW_REMOTE_LLM=1`.
- A model without tool calling still plans research questions; ordinary searches then use the rule agent.

## 8. If something goes wrong

| Problem | Fix |
|---|---|
| `check_setup` says the re-ranker doesn't match the data | your export differs from Trisha's; tell her, or retrain: `python eval/train_ranker.py --dense qwen3 --test` |
| "remote model blocked" in Details | expected without `OBSERVER_ALLOW_REMOTE_LLM=1` (see section 7) |
| `check_llm` [1] fails | endpoint name, host (with `https://`, no trailing slash) or token is wrong |
| The site answers slowly | the first question loads Qwen (about 30 s); afterwards 5–20 s per research question |
| `/health` says knowledge "built-in list only" | run `python scripts/update_vocab.py` |
| Port 8000 in use | `lsof -ti:8000 \| xargs kill`, or use `--port 8001` |

Tracing every model call (Langfuse / LangSmith) is optional: see `docs/TRACING.md`.
