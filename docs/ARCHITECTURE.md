# Architecture

Observer IR runs on one computer: the service, the search index, the learned re-ranker and the language model
(Qwen through Ollama). It runs only with the visit transcripts included and with the re-ranker trained on that same
data; if either is missing or out of date it stops and says why. Why each scoring step works the way it does:
[APPENDIX_SCORING.md](APPENDIX_SCORING.md).

![Architecture layers](architecture.png)

## The layers

Each layer uses only the layers below it. The evaluation scripts call the same code the service uses.

| # | Layer | What it does | Code | Models and files | Scripts that check it |
|---|---|---|---|---|---|
| 1 | **Data** | One record per visit: notes, diagnoses + ICD-10 codes, medications, orders, blood pressure, sex, age, and the **transcript** (Doctor / Patient lines, Affect and Proficiency labels). Records which data was used (fingerprint). Stops if the transcripts are missing | `core/data.py` | `data/Tables/*.csv` (export), `data/Tables/transcripts/<visit number>.xlsx`; never in git | `scripts/check_setup.py`, `scripts/check_no_notes.py`, `eval/structured_labels.py --check` |
| 2 | **Candidates** | Splits each visit into 512-word chunks (each with a diagnosis / medication header), adds synonyms to the question, and scores chunks with two keyword methods; each visit gets its best chunk score | `core/retrieval.py`, `core/clinical.py` (synonyms) | BM25, TF-IDF (built in memory at start-up); optional embeddings: **Qwen3-Embedding** (replacing MiniLM) | `eval/harness.py`, `eval/chunk_sweep.py`, `eval/ablation.py` |
| 3 | **Context** | Labels every mention of the concept as affirmed, denied, family history or past history (NegEx-style rules). In transcripts, questions ("any chest pain?") don't count | `core/clinical.py` | rules (no model) | `eval/redteam.py` (context traps), `tests/` |
| 4 | **Ranking** | 16 measurements per (question, visit) → **learned re-ranker** → probability of relevance. Guard for denial / family / past-history questions. Keeps visits scoring at least 85% of the top one | `core/ltr.py`, `core/retrieval.py`, `core/agent.py` (cutoff) | **`models/ltr.json`** (logistic regression, trained on this data with transcripts; refused if trained on other data) | `eval/train_ranker.py`, `eval/dynamic_k.py`, `eval/targeted_tests.py` (bias) |
| 5 | **Agent** | Turns a chat message into searches and an answer. **Rules** read filters (sex, age, year) and "show me more"; the **model** picks search words, expands the query, opens visits and writes the cited answer. Without a model, the rule agent answers by quoting | `core/lc_agent.py` (LangChain), `core/agent.py` (rules) | **Qwen 2.5 7B** (3B on small laptops) through Ollama; Claude / Databricks only with approval | `eval/agent_eval.py`, `eval/context_eval.py`, `eval/expansion_eval.py`, `eval/latency_cost.py` |
| 6 | **Guardrails** | Refuses identity requests; redacts identifiers in every answer, passage and tool result; citations must be visits a search returned, otherwise the quoted answer is used; scope warnings | `core/generate.py`, `core/clinical.py` | rules (no model) | `eval/redteam.py` (95 probes, planted identifiers) |
| 7 | **Service and page** | Local web service on 127.0.0.1 (`/chat`, `/search`, `/answer`, `/visits`, `/visit`, `/health`); page that lists every visit, then a chat with results, filter chips, a Full visit view and saved conversations; command-line chat; logs with IDs only | `app/service.py`, `app/index.html`, `app/cli.py`, `core/logs.py` | — | `eval/redteam.py` (service probes), `tests/` |
| 8 | **Evaluation** | Answer key, metrics, every experiment, and one-command runs | `eval/metrics.py`, `eval/*.py`, `data/golden_set.jsonl` | — | `scripts/gpu_suite.py`, `scripts/reproduce.ps1` / `.sh` |

## Models

| Model | Role | Runs where | Status |
|---|---|---|---|
| `models/ltr.json` | Learned re-ranker: logistic regression on 16 keyword/context features + 2 Qwen3-Embedding features (weights only, no record text) | in the service | **default**; refitted on the main key, Rachel's LLM-assisted labels (30 Nov): dev 0.658, test 0.625 as served (BM25 0.506) |
| Qwen 2.5 7B / 3B (Ollama) | Agent: search words, query expansion, cited answers | locally through Ollama (GPU if available) | default `ollama:qwen2.5:7b`; full evaluation on a GPU machine (`docs/GPU_TESTING.md`) |
| Qwen3-Embedding 0.6B | Meaning-based search (embeddings) | locally, downloaded once | **replacing MiniLM** wherever embeddings are used; comparison run pending |
| MiniLM (all-MiniLM-L6-v2) | Earlier embedding model | locally | to be replaced by Qwen3-Embedding; no longer in the default path |
| bge, e5, MS MARCO cross-encoder | Experiments only | locally | not in the default path |
| Claude Haiku, Databricks endpoint | Remote alternative for the agent | remote | blocked unless `OBSERVER_ALLOW_REMOTE_LLM=1` after lab / IRB approval |

BM25 and TF-IDF are scoring formulas, not trained models; their indexes are built in memory at start-up.

## Scripts

| Script | Purpose | Output |
|---|---|---|
| `scripts/check_setup.py` | Notes fingerprint, transcripts matched, visits, re-ranker matches the data, packages, model with tool calling | checklist |
| `scripts/warm_index.py` | Builds the index once in the foreground (GPU or CPU, progress, memory) and fills the embedding cache, so the service starts in seconds | console |
| `scripts/check_no_notes.py` | Before a commit: blocks data files, spreadsheets, logs, and any 10-word run copied from notes or transcripts | OK / BLOCKED |
| `scripts/gpu_suite.py` | Every evaluation in order on a GPU machine, one summary | `results/<date>_gpu_suite.md` |
| `scripts/reproduce.ps1` / `.sh` | The full set of reported results | `results/*.md` |
| `eval/structured_labels.py` | Answer key from structured fields (`--check`, `--write`) | `data/golden_set.jsonl` |
| `eval/import_category_labels.py` | Rachel's label sheet for the category query set -> the main answer key | `data/golden_category.jsonl` |
| `eval/query_type_eval.py` | nDCG@10 by category, wording and topic area (95% intervals; test by default; `--llm` adds the agent) | `results/*_query_types.md`, `.png` |
| `eval/silver_eval.py` | Reference: systems scored on the earlier reviewed silver standard | `results/*_silver_standard.md` |
| `eval/make_split.py` | Reference: train / dev / test split of the earlier code-based key | `data/golden_set.jsonl` |
| `eval/train_ranker.py` | Fit the re-ranker with topic-grouped 5-fold CV on dev (C and `--dense qwen3` chosen out of fold), final fit on dev; `--test` scores test | `models/ltr.json`, `results/*_ranker.md` |
| `eval/faithfulness_eval.py` | A local LLM judge checks each cited claim against its visit | `results/*_faithfulness.md` |
| `eval/harness.py` | Compare search systems (dev, or `--split test`) | `results/*_summary.md` |
| `eval/chunk_sweep.py` | Chunk size × aggregation, re-ranker pool, candidates per retriever (`--dense qwen3`) | `results/*_chunk_sweep.md` |
| `eval/dynamic_k.py` | How many results to show (the 85% cutoff) | `results/*_dynamic_k.md` |
| `eval/ablation.py` | Remove one component at a time | `results/*_ablations.md` |
| `eval/targeted_tests.py` | Bias: miss rate and false positives by sex and age | `results/*_targeted_tests.md` |
| `eval/redteam.py` | 95 safety probes | `results/*_redteam.md` |
| `eval/agent_eval.py` | Agent on single questions and scripted conversations (`--context fast`, `--limit`) | `results/*_agent_eval.md` |
| `eval/context_eval.py` | Snippets vs full visits for the agent | `results/*_context.md` |
| `eval/expansion_eval.py` | Synonym rules vs model-written searches | `results/*_expansion.md` |
| `eval/latency_cost.py` | Time per search and per chat turn; cost if a paid model were approved | `results/*_latency_cost.md` |
| `eval/error_analysis.py` | Which relevant visits each system misses | `results/*` (IDs only) |
| `eval/make_label_pool.py`, `eval/import_labels.py` | Hand-labeling sheet out, hand labels in | label sheet (never committed), `data/golden_set.jsonl` |
| `eval/silver_label.py` | Optional LLM-judge cross-check of the labels (not in the default pipeline) | `results/silver/` (never committed) |

## One chat turn

1. **Input guard.** Requests for identities or whole records are refused before any model call; advice and statistics
   questions get a warning.
2. **Rules read the message.** Filters (sex, age, visit year) and "show me more" paging come from the researcher's
   words. A follow-up gets a one-line note naming the earlier concept.
3. **Model loop (LangChain `create_agent`).** Qwen reads the conversation (trimmed) and calls `search_visits` one or more
   times with its own search words (abbreviations, generic and brand names, lay terms). It may call `get_visit` for a
   visit a search returned. Limits per turn: 8 tool calls and 10 model calls (fewer in the `fast` setting), and a
   timeout on every model call.
4. **Search.** Candidates → context labels → learned re-ranker (with the guard) → filters → 85% cutoff → one page of
   visits with diagnoses, how the concept is mentioned, and a redacted passage.
5. **Output checks.** Every cited visit must have come from a search in this conversation; the answer must cite or
   abstain; identifiers are redacted. Otherwise the quoted (extractive) answer is used.
6. **Memory and logs.** The session's messages are kept in memory; the log records searches, opened visits, checks,
   timings, tokens and cost, never note text.

## Deployment notes

- **Local only:** the service binds to 127.0.0.1 and accepts only `localhost` and `127.0.0.1` Host headers; API docs
  pages are off. Docker publishes 127.0.0.1:8000 and mounts the data read-only; the image contains `models/` but never
  the data.
- **Start-up checks:** missing transcripts, or a re-ranker trained on other data, give a 503 with the reason (the page
  shows it). No quiet switch to another system.
- **Model choice (`OBSERVER_LLM`):** `ollama:qwen2.5:7b` (default), `ollama:qwen2.5:3b` for 8 GB laptops, `none` for
  the rule agent; remote models only after approval. On a laptop without a GPU use `OBSERVER_AGENT_CONTEXT=fast`.
- **Not included:** authentication, multiple users, persistent conversations.
