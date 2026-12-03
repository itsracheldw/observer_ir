# CLAUDE.md: project context for Claude Code

Read this first. It records everything decided so far, so a new session can continue the work without the earlier chat.

## Project

**Observer IR**: CIS 5980 AI Capstone (AI Engineering track), University of Pennsylvania.
- **Team:** Rachel Wu (repo owner, `itsracheldw/observer_ir`) and Trisha Raju (fork `trishar01/observer_ir`).
- **TA:** Kyle Sullivan. **Data owner:** Dr. Kevin Johnson's lab (the Observer project).
- **Goal:** a conversational research assistant over Observer clinic-visit data (OMOP tables). A researcher asks
  "Which patients are on blood thinners?", then "only women", "over 60", "show me more". The system searches the
  visits, answers with citations like `[V123]`, and runs fully on the researcher's computer.
- **Working branch:** `claude-updates` on the fork. `main` is untouched. Commit here; the team reviews and merges
  through a pull request.
- **User environment:** Windows + PowerShell. Give PowerShell commands, one command per line. `Set-ExecutionPolicy`
  and `Activate.ps1` are separate commands.

**Branch `advanced-agent` (1 Dec, off `claude-updates`):** research mode (cohort tools, analytics, Insights panel)
and a cross-encoder option; see `docs/RESEARCH_MODE.md`. Not yet measured on real data: run
`eval/cross_encoder_eval.py` and try research questions in the page before merging. Since 2 Dec (TA meeting): the LLM
plans every research question (JSON), follow-ups about "these patients" stay in the previous answer's group, the model
labels text-only mentions with a fixed status set (structured output), vocabularies come from RxNorm / RxClass and the
abbreviation meta-inventory (`scripts/update_vocab.py`, files not committed), and optional Langfuse / LangSmith tracing
with content hidden by default (`docs/TRACING.md`). K-fold was deprioritized by the team. 3 Dec: **pivot to the category query set** (see Labels):
`eval/query_type_eval.py` scores systems and the agent (without / with a model) by category, wording and topic area
(95% bootstrap intervals, chart, test split by default; gpu_suite step `query_types`); `docs/RUN_ON_MAC.md` is Rachel's guide to run everything on her Mac and to switch to a Databricks
endpoint (`scripts/check_llm.py` tests an endpoint with made-up text); research-mode model calls now count toward
`OBSERVER_MAX_COST_USD`.

## Hard rules (privacy and data) — never break these

1. **Real data stays local.**
   - `data/Tables/` (the live Observer export, from Rachel's Penn Box folder) is in `.gitignore`. Never `git add` it,
     never remove that ignore rule, never commit any CSV of records.
   - The user explicitly decided the data stays local only.
   - History was rewritten on 2026-11-24 (Rachel's decision, git-filter-repo): `data/Tables/`, the root
     `audit_logs.csv` / `labs_part2.csv` and `results/*_per_example.csv` / `*_failures.csv` are in no commit on either
     GitHub repo. Old commit IDs are still reachable on GitHub (e.g. via upstream PR #1) until GitHub Support purges
     them. Anyone with a clone from before that date must re-clone, never push from it.
2. **Never commit files that contain note text.** These are already ignored; keep it that way:
   - `results/*_per_example.csv`
   - `results/*_failures.csv`
   - `results/label_pool*`
   - `results/label_disagreements*`
   - `results/silver/`
   - `logs/`
3. **No note text in docs or reports.**
   - README, cards, docs and `results/*.md` reports use visit IDs only. Use "…" placeholders in examples.
   - Before committing, scan new or changed files for 10-word sequences copied from `data/Tables/note.csv`.
4. **No real records to remote/commercial APIs without lab/IRB approval.**
   - Remote models (Claude, Databricks, OpenAI) only run with `OBSERVER_ALLOW_REMOTE_LLM=1`, capped by
     `OBSERVER_MAX_COST_USD` (default $5).
   - Kyle said this guard isn't needed; the team kept it because of the IRB plan. Don't remove it.
5. **No synthetic data.** The system uses only the live export. (`data/corpus.jsonl` and `eval/retrievers.py` are
   old leftovers from `main`; they're unused.)
6. **Docker image never contains the data.** The data is mounted read-only (`.dockerignore` excludes it).
7. **Docs wording.** Write docs from information the team provided, not web research. Keep them short and plain.
8. **Never write the user's email** into any file or request.

**Approved storage (2026-11-20):** the lab approved keeping the data in a Penn-managed Google Drive (that is how Trisha received it). Colab may be used for GPU runs **only with a Penn-managed Google account**: `colab/observer_ir_colab.ipynb` copies the data from that Drive to the session's temporary disk, pushes only `.md` reports, and deletes the data at the end. Never a personal Google account or a personal Colab.

## Data facts

- **Searchable visits:** 104 visits / 101 patients with transcripts (94 / 93 with notes; 10 have only a transcript).
  Notes tables fingerprint `bc3b04e89390`; full fingerprint (notes + transcripts) **`dfcb6abf7fd1`**, which reports
  and `models/ltr.json` record (`python scripts/check_setup.py`). The retrained re-ranker (C = 0.3, 1,467 pairs, 247
  relevant) was pushed by Trisha in commit 4e986ae.
- **The system runs only with transcripts and the re-ranker retrained on them (user decision 2026-11-18).** No
  transcripts -> `core.data.DataError`; `models/ltr.json` trained on other data -> `core.retrieval.RankerMismatch`
  (checked where the real data is present); the service answers 503 with the reason, never a quiet fallback.
  `OBSERVER_TRANSCRIPTS=off` exists only to reproduce the notes-only comparison table.
- **Box export:** about 98 of about 220 recorded visits.
- **Transcripts (added by Rachel to Box, 2026-11-18):** one Excel workbook per visit, named `<visit number>.xlsx` (`.csv` also
  read; `.xlsx` wins if both; the first sheet with a Transcript column, header row found by it; `~$` lock files ignored;
  needs `openpyxl`, in requirements.txt), columns
  Timestamp, Speaker (Doctor / Patient), Transcript, Affect (e.g. Interest/Attentiveness; Responsiveness/Engagement),
  Proficiency (e.g. Computer use). They go in `data/Tables/transcripts/` (covered by the `data/Tables/` ignore rule).
  `core/data.py` adds each to visit V<number> as "[Transcript]" + "Speaker: words" lines, plus a "[Transcript labels]"
  line; fields `has_transcript`, `affect`, `proficiency`. Transcripts whose number isn't in visit_occurrence are
  skipped; a visit with only a transcript is included. `OBSERVER_TRANSCRIPTS=off` = notes only (fingerprint back to
  `bc3b04e89390`). In transcripts, clauses ending in "?" are not counted as mentions (`core/clinical.py`).
  `check_setup.py` reports matched / unmatched files.
  **Results on the real files (2026-11-17):** 104 visits / 101 patients with transcripts (10 have only a
  transcript); `structured_labels.py --check` = 0 differ, so the labels hold on all 104 visits.
  nDCG@10 notes only -> with transcripts: observer_sparse dev 0.617 -> 0.636, test 0.368 -> 0.381; observer_ltr dev
  0.713 -> 0.717, test 0.587 -> 0.629 (recall up in all four). Preventive gains most (LTR dev 0.085 -> 0.590, test
  0.390 -> 0.805); plan and long_nl drop on dev. **Decision: transcripts on** (default when the folder has files).
  The Box workbooks have a sheet named "Annotations"; the loader uses the first sheet with a Transcript column and
  silences openpyxl's harmless print-area warning.
  **Re-ranker retrained with transcripts (2026-11-17, C = 0.3):** dev leave-one-query-out 0.744 (notes-only model
  0.715), test 0.642 without the guard, 0.627 as shipped (with the guard). Recovers plan 0.29 -> 0.49 and inferential
  0.60 -> 0.79 on dev. Top weights: in_diagnosis +1.42, bm25_mean +1.03, tfidf +0.59, affirmed +0.46; negated still
  -0.21, so the guard stays. This model is the committed `models/ltr.json` (Trisha commits it from her laptop).
  **Still to do:** confirm every file matched (`check_setup.py`).
- **Tables used:**
  - `visit_occurrence`, `person`
  - `note` (HTML-decoded; progress notes first)
  - `condition_occurrence` (ICD-10 in `concept_code`)
  - `drug_exposure` (`description`)
  - `procedure_occurrence` (`name` = REFERRAL / IMMUNIZATION/INJECTION / IMAGING…, plus `description`)
  - `measurement` (`bp_systolic`, `bp_diastolic`)
- **Visit length:** about 1,368 words on average, which is 3.4 chunks at 512 words or 12.6 at 128.

## Architecture (where things are)

| Part | File | Notes |
|---|---|---|
| Data loader | `core/data.py` | `load_visits()`, `fingerprint()`; all text files are opened with `encoding="utf-8"` (Windows) |
| Retrieval | `core/retrieval.py` | see "Retrieval details" below |
| Clinical rules | `core/clinical.py` | NegEx-style context (affirmed / negated / family / historical); 26 synonym groups; `normalize_query`; identity-request regex and refusal text; scope notes |
| Learned re-ranker | `core/ltr.py`, `eval/train_ranker.py` | logistic regression on 16 features per (question, visit); `models/ltr.json`; leave-one-query-out tuning of C |
| Tool agent (default) | `core/lc_agent.py` | LangChain `create_agent`; tools `search_visits` and `get_visit`; see "Agent details" below |
| Model backends | `core/lc_agent.py` `make_chat_model` | `ollama:<model>` (default `ollama:qwen2.5:7b`); `claude:haiku`; `databricks:<endpoint>`; `openai:<model>` |
| Rule agent (fallback) | `core/agent.py`, `core/llm.py` | rule planning, extractive answers |
| Output checks | `core/generate.py` | `redact()` on every answer, snippet and tool result; `check_answer`; extractive answers |
| Service | `app/service.py` | FastAPI on 127.0.0.1:8000 (see "Service details" below) |
| Clients | `app/index.html`, `app/cli.py` | the page escapes every server field with `esc()` (the red team checks this; avoid template strings with unescaped values) |
| Logs | `core/logs.py` | JSON lines in `logs/observer.log`: IDs, timings, checks, never note text |

**Retrieval details** (`core/retrieval.py`):
- Retrievers: BM25 + TF-IDF fused by RRF k=60, plus optional dense embeddings (MiniLM, bge, e5, Qwen3-Embedding-0.6B).
- Chunks: 512 words for sparse and 180 for dense, with 1/8 overlap and a diagnosis/ICD/meds/date header on every chunk.
- Chunk-score aggregation (`agg`): `max`, `mean`, `max_mean` or `top75`.
- Re-ranking: context reranking (×0.3 / 0.5 / 1.4 / 1.5), an optional cross-encoder, or the learned re-ranker.
- `multi_query_search`.
- Systems by name:
  - `bm25`, `tfidf`
  - `observer_sparse` (hand-set weights; fallback when `models/ltr.json` is missing)
  - `observer_mean` (128-word chunks, mean)
  - `agent_sparse` (no synonym rules)
  - `observer_ltr` (**default** in the service, Docker and the eval scripts, chosen by the user 2026-11-17; with an
    intent guard for denial / family / past-history questions, see `intent_guard` in `core/retrieval.py`)
  - `qwen3`, `hybrid_qwen3`, `observer_qwen3`, `observer`, `observer_bge`, `observer_ce`

**Agent details** (`core/lc_agent.py`):
- Tools:
  - `search_visits(query, offset)`: 8 visits per page (5 in `fast`), cutoff at 85% of the top score. Sex, age and year
    filters and "show me more" paging are set by rules from the researcher's words (`core.agent.rule_plan`), not by
    the model: qwen2.5:3b invented age and year bounds that emptied every result.
  - `get_visit(id)`: only for visits a search already returned; up to 1,500 words; redacted.
- The model writes its own query variants.
- **Conversation memory (2026-11-22):** follow-ups use the earlier results. "which of them / do they also / and X?" search the new concept only among the previous results (`narrow`, filters kept; later refinements and paging stay inside that set until a new question); "what about X?" keeps the group; "what medications are they on?" / "their diagnoses" list them for the visits shown (`describe`); "tell me more about V12" summarizes a visit shown in the conversation (`visit`). A new age or year limit replaces the earlier one ("between 60 to 65" after "over 60" = 60-65). Same for the rule agent and the Qwen agent.
- Memory: InMemorySaver per session, trimmed to about 6,000 tokens.
- Limits: 8 tool calls and 10 model calls per turn (default preset); every model call has a timeout (300 s default).
- Answers must cite visits that a tool returned; otherwise the extractive fallback is used.
- `make_agent` returns the rule agent when there's no model, the model has no tool calling (e.g. gemma2), or
  `OBSERVER_AGENT=rules`.

**Service details** (`app/service.py`):
- Endpoints: `/chat`, `/search`, `/answer`, `/visits` (browse list, structured fields only; listed visits count as
  shown, so Full visit opens them), `/visit/{id}`, `/health`.
- Page (`ui` branch): all visits first (a table: date, patient, diagnosis + ICD pairs, meds count, source; month
  headers, sort by date or age, quick filters in the browser, rows expand) with the search box docked at the bottom; after a question, chat left and
  results right with a Search results / All visits switch; filter chips send "any sex" / "all ages" / "any year"
  (`CLEAR_CUES` in `core/agent.py`); History saves questions and cited visit IDs only, in the browser's localStorage
  (rename in place). Cohorts: named sets of visit IDs (localStorage, IDs only), saved from search results (all
  matching or ticked visits), created empty, edited by ID, from an All visits row, or with × in the cohort view.
- TrustedHost allows only localhost and 127.0.0.1.
- The API docs pages are off.
- `/chat` never returns a bare 500: on any agent error it prints the traceback in the uvicorn window, answers with the
  rule agent, and puts the error in `fallback`.

**Settings:**
- `OBSERVER_LLM`: default `ollama:qwen2.5:7b`.
- `OBSERVER_SYSTEM`: retrieval system; the default is `observer_ltr`. Missing or mismatched `models/ltr.json` -> 503
  with the reason (no fallback). `observer_sparse` is only a fallback for embedding models that can't download.
- `OBSERVER_TRANSCRIPTS`: required; `off` only for the notes-only comparison.
- `OBSERVER_AGENT`: `tools` (default) or `rules`.
- `OBSERVER_AGENT_CONTEXT`: `default`, `short` or `fast` (presets in `core/lc_agent.py`; `fast` = 5 results of 250
  characters, no `get_visit`, 3 tool / 4 model calls, 300-token replies, 4,096-token window, 180 s timeout per call).
- `OBSERVER_ALLOW_REMOTE_LLM` and `OBSERVER_MAX_COST_USD`: remote-model gate and spending cap.
- `OLLAMA_HOST`; `ANTHROPIC_API_KEY`; `DATABRICKS_HOST` and `DATABRICKS_TOKEN`.
- `OBSERVER_EMBED_CACHE`: folder for the embedding cache (default `data/Tables/.embeddings`); in Colab a folder on the
  Penn Drive, so a new runtime skips the ~15-minute embedding. The service builds the index once under a lock
  (`BUILD` in `app/service.py`): before 26 Nov, `/health` polling during start-up started parallel builds.

## Labels

- **Main answer key since 3 Dec: the category query set** (a pivot, not an add-on). `data/category_queries.csv`:
  200 queries = 8 categories (plain condition or finding, negation, abbreviations and shorthand, temporal status, rare
  or specific terminology, medication or procedure, long or ambiguous natural language, inferential) x 5 topic areas x
  5 wordings (clinical, lay, long_sentence, shorthand, misspelling); 40 topics (`topic_id`, e.g. PLN01), each one need
  asked five ways. Split by topic: dev 24 topics / 120 q, test 16 / 80 (15 dev + 10 test per category); no train.
  Labels: Rachel's sheet keyed by `query_id` (1 / 0 / unsure, PennChat as before) ->
  `python eval/import_category_labels.py <sheet> --write` -> `data/golden_category.jsonl` (default `GOLDEN` once it
  exists; until then the reference key with a stderr note). Re-ranker: topic-grouped 5-fold CV on dev chooses C and
  the Qwen3 features, final fit on all of dev, test once (`train_ranker.py --test`); dev scores of observer_ltr are
  in-sample. `query_type_eval.py` defaults to test. `colab/observer_ir_colab.ipynb` picks up the newest sheet from the Drive folder `DRIVE_LABELS`, imports it, refits the re-ranker first (gpu_suite step order) and reruns every evaluation. Pivot reason (user's words): the earlier queries were all over the
  place; the category set makes them match the categories. **Needs Rachel's labels and a Colab/Mac run.**
- **Earlier keys, kept as reference only** (explain the pivot; nothing tuned on them): the first LLM-assisted key
  below, the code-based key and the silver standard.

**First LLM-assisted key (main key 30 Nov - 3 Dec, now reference):** `data/golden_llm.jsonl`
(`eval/import_llm_labels.py`). Her sheet: 154 queries x 226 visit numbers; kept 127 Part A queries (train 75 / dev 28 /
test 24). Mapping check: her "I10" query vs our I10 labels Jaccard 0.97. `OBSERVER_GOLDEN=data/golden_llm.jsonl` or
`data/golden_set.jsonl` re-scores against a reference key; the label scripts (structured_labels, make_split,
import_labels, import_silver_standard) always use `STRUCTURED`.

**Code-based key (the main key until 30 Nov, now reference):**

- **Golden set:** `data/golden_set.jsonl` has 51 questions (L01–L33, N01–N18). Each has `split` (train / dev / test,
  `eval/make_split.py`, seed 5980; since 2026-11-22)
  and binary labels (1 = relevant, 0 = not).
- **How labels are made:** `eval/structured_labels.py` encodes the rules. A visit is relevant when its structured
  record shows the concept:
  - an ICD-10 code prefix
  - a medication order (supplies such as pen needles don't count; loop diuretics don't count as blood-pressure drugs)
  - a REFERRAL, immunization or mammogram order
  - blood pressure of 140/90 or higher
- **Checking:** `python eval/structured_labels.py --check` must print "0 previously labeled questions differ". It
  reproduces all 31 original questions exactly. `--write` writes the labels and never overwrites hand labels.
- **Coverage:** 46 labeled since 23 Nov: train 21, dev 15, test 10. Eight questions with no structured field (L32, N01, N05, N06, N07,
  N10, N13, N16) took the visits Rachel confirmed in her silver standard (`eval/import_silver_standard.py`); they keep
  their split. Still unlabeled: L33, N02, N04, N11, N18. Results before 23 Nov used 38 (train 20 / dev 10 / test 8). L32, L33, N11 (to be
  hand-labeled) are in train. **Protocol:** train fits the re-ranker; dev picks every setting (chunk size, aggregation,
  depth, cutoff, transcripts, embeddings, C, Qwen3 features); test once. The committed `models/ltr.json` is fitted on
  train only (2026-11-23), so its dev scores are out-of-sample.
  - Labeled by the same method among the newer questions: N03 referrals, N08 vaccines, N09 insomnia, N12 shortness of
    breath, N14 mammogram, N15 headache, N17 opioids.
  - 5 questions are still skipped until hand-labeled: L33, N02, N04, N11, N18. Hand labels go in with `eval/import_labels.py` (label sheet from
    `eval/make_label_pool.py`).
- **Rachel's silver standard (23 Nov):** `data/silver_standard.jsonl`, 140 questions from her reviewed document
  (wording + visit IDs only; evidence text left out): 102 with confirmed visits, 16 marked "transcript needed"
  (`partial`), 4 whose evidence is only in the surveys (the system doesn't load them), 18 with none. Labels come from
  a person reading the visits, not the rules, so they test the imitation caveat below. Held out: nothing is fitted or
  tuned on them. `python eval/silver_eval.py` (gpu_suite step `silver`) scores the systems and compares her labels with
  the rule labels for 18 shared concepts (Jaccard 1.00 for type 2 diabetes and blood thinners; 0.29 for uncontrolled
  hypertension, where the rules use one BP reading ≥ 140/90 and she required high BP while on medication).
- **Optional cross-check, not in the default pipeline:** `eval/silver_label.py` (LLM judges, Krippendorff's alpha,
  Cohen's kappa, human sample). The user chose structured labels instead of this.
- **Known circularity:** labels and the chunk header share a source (diagnoses and medications). The learned
  re-ranker's top weight is "concept in diagnosis list". Report the gains as partly label imitation until a
  hand-labeled sample measures them.

## Current results (structured labels, `OBSERVER_LLM=none`, verified on this branch)

| System | Dev nDCG@10 (30 q) | Test nDCG@10 (8 q) | Test MRR |
|---|---|---|---|
| bm25 | 0.491 | 0.373 | 0.416 |
| tfidf | 0.494 | 0.317 | 0.456 |
| agent_sparse | 0.519 | 0.326 | 0.439 |
| observer_sparse | 0.617 | 0.368 | 0.548 |
| observer_mean | 0.689 | 0.500 | 0.588 |
| observer_ltr | 0.715 (leave-one-query-out) | 0.591 | 0.692 |
| observer_ltr, retrained with transcripts (default; 104 visits) | 0.744 (leave-one-query-out) | 0.627 (0.642 no guard) | 0.688 |

**Chunk sweep** (observer_sparse, dev): mean aggregation is best at every size (128 words: max 0.596 vs mean 0.689;
whole visit 0.640). Reranker pool: 10 gives 0.615; 20, 50 or all give 0.617.

**Bias** (observer_sparse, dev), miss rate and false-positive share vs share of visits:

| Group | Miss rate | False-positive share vs share of visits |
|---|---|---|
| Women | 0.63 | 56% vs 53% |
| Men | 0.58 | 44% vs 47% |
| Age <50 | 0.56 | 34% vs 34% |
| Age 50–69 | 0.64 | 45% vs 40% |
| Age 70+ | 0.58 | 21% vs 26% |

**Other checks:**
- Red team: 95/95, including family 10, planted identifiers (phone, email, SSN, MRN, name, DOB, address) shown present
  in the raw text and absent from every output.
- Agent: rule agent 25/25 conversation turns. Qwen 2.5 7B (GPU): 23/25, 8/55 fallbacks, p50 16.8 s.
- Unit tests: 136 pass with the real data (Colab, 28 Nov). Without data (CI) 72 pass and 64 skip.
- Latency: search p50 103 ms (Trisha's laptop) / 340 ms (M4 run); chat turn without a model p50 0.3 s; with Qwen 7B on
  an M4 p50 5.4 s, p95 38.7 s.
- Cost if Claude is approved: Haiku 4.5 at $1/$5 per million tokens is about $0.003 per chat turn; Sonnet 5 at
  $2/$10 is about $0.005. Keep these estimates in the docs (Kyle asked).

## Commands (PowerShell)

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt            # + requirements-dense.txt for embeddings / cross-encoder
python scripts\check_setup.py              # notes bc3b04e89390, transcripts matched, 104 visits, re-ranker matches, tool calling
python -m pytest -q tests                  # 136 passed with data
python eval\structured_labels.py --check   # 0 differ
python eval\redteam.py                     # 95/95
python eval\train_ranker.py --test
python eval\harness.py                     # dev;  add --split test for held-out; --systems a b c to pick
python eval\chunk_sweep.py                 # --dense qwen3 / minilm on a machine with the models
python eval\targeted_tests.py              # bias by error rates
python eval\agent_eval.py --llm none ollama:qwen2.5:7b ollama:llama3.1:8b ollama:qwen2.5:3b
python eval\expansion_eval.py --llm ollama:qwen2.5:7b
python eval\latency_cost.py --llm ollama:qwen2.5:7b
powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1   # everything (set $env:OBSERVER_LLM first)
$env:OBSERVER_LLM = "ollama:qwen2.5:7b"; uvicorn app.service:app --port 8000   # open http://127.0.0.1:8000
```

Ollama must be running (`ollama serve`) with `ollama pull qwen2.5:7b`; use `qwen2.5:3b` on 8 GB laptops. gemma2 has no
tool calling and falls back to the rule agent.

**Trisha's laptop has an Intel chip (no usable GPU): Ollama runs at 100% CPU.** A full `agent_eval` with default
settings did not finish overnight. Use `--context fast`, a small model and a subset (`--limit 10 --conversations 3`);
reports are rewritten after each model and Ctrl+C keeps the finished ones.

**First real-model run (2026-11-17, qwen2.5:3b, `--context fast --limit 10 --conversations 3`, CPU):**
rule agent nDCG@10 0.846, 11/11 turns, 0.24 s p50; qwen2.5:3b nDCG@10 0.625, 4/11 turns, 9/21 fallbacks, 52 s p50,
~2,300 tokens per turn. No citation or identifier failures (the guardrails held). Follow-ups ("only women", "only
visits in 2024") reached the model without the earlier question (trimmed memory), so it searched nothing. A first fix
(a note carrying the previous filters) made it worse: on the second run (3/11 turns) the model invented filters on
the first question (ages 40-50, years 2012-2022, so no results) and the note carried them forward. Final fix: the model
no longer sets filters at all; rules parse them from the message, as in the rule agent (11/11). The model chooses
search terms, expands the query and writes the answer; a follow-up gets a one-line note naming the earlier concept.
Rerun to measure. Part of the nDCG gap is by construction (fast shows 5 visits per search).

**GPU testing handed to Rachel (2026-11-18):** `docs/GPU_TESTING.md` is her guide. Rachel is already a collaborator on the fork. She
clones it, works on `claude-updates`, runs `python scripts/gpu_suite.py` (every step; summary in
`results/<date>_gpu_suite.md`) and `python scripts/check_no_notes.py`, then pulls and pushes the reports straight to
`claude-updates`, with no pull request. Pull before starting new work, as her reports may have landed.

**Colab rerun (2026-11-22, Tesla T4, Trisha; `results/2026-11-22_*`):** reproduces the M4 numbers. Embeddings dev
qwen3 0.689 vs minilm 0.462, observer_qwen3 0.727 (test 0.433 vs observer 0.399). Agent Qwen 7B 21/25 turns, 7/55
fallbacks, nDCG 0.625, p50 5.9 s; 3B 24/25, 28 fallbacks. The 7B misses were C1 follow-ups ("only women", "those over
60", "what about men?") where the model made no search (it passed them on the M4 run), so since 2026-11-22 the agent
searches by rules when the model skips the search on a follow-up. Expansion: Qwen + rules 0.646 now edges rules 0.636
(within noise). Context: full visits nDCG 0.674, citation precision 0.779 at 2x tokens. Chat turn p50 2.5 s, p95 8.2 s on
the T4.

**Colab run 2026-11-23 (T4; `results/2026-11-23_*`), after the train/dev/test split:** re-ranker fitted on train
(1,374 pairs, 180 relevant); dev chose **Qwen3 features, C = 0.1**: dev nDCG@10 0.828 (keyword only 0.806;
observer_sparse + qwen3 0.780), 5-fold over train + dev 0.797, **test 0.693** (was 0.627). Committed as
`models/ltr.json` (dense "qwen3", data dfcb6abf7fd1, records d1240636846d). Agent on dev (10 q): Qwen 7B 22/25 turns,
**1/35 fallbacks** (citation retry works; was 7/55), nDCG 0.776 vs direct 0.848; 3B 24/25, 0/35. Expansion (dev):
Qwen + rules **0.793** > rules 0.747 > Qwen 0.680 > none 0.637. Faithfulness (Qwen 7B judging Qwen 7B, 17 dev
questions, 66 claims): 68% supported, 18% partly, 14% unsupported. Chat p50 2.4 s; **service start-up 910 s** (Qwen3
embeddings of every visit). Not run: retrieval, cutoff, redteam, bias.
Fixed after it (2026-11-23): refinements / "show me more" always search the earlier concept (Qwen searched "over 60"
and "only visits in 2024" literally, no results); when no returned visit mentions the concept the Qwen agent abstains
with the weak-match warning ("leprosy"); embeddings cached in `data/Tables/.embeddings/` (checked against the model
on load), so start-up is fast after the first time. The default system now needs `requirements-dense.txt`
(sentence-transformers); tests that build `observer_ltr` skip without it (CI).

**Colab run 2026-11-27 (T4; `results/2026-11-27_*`), after Rachel's labels (train 21 / dev 15 / test 10):**
re-ranker refitted (Qwen3 features, C = 0.1, 1,451 pairs): dev 0.616, 5-fold 0.689, test 0.624 (MRR 0.763; hand-set
+ Qwen3 0.437). Not comparable with 23 Nov: the new questions have no code to match. Harness dev: ltr 0.645 > sparse
0.546 > mean 0.525 > bm25 0.464. Bias miss rates F 0.49 / M 0.46, <50 0.45 / 50-69 0.44 / 70+ 0.56. Weights:
bm25_mean +1.44, in_diagnosis +1.00, negated -0.13. Red team 93/95: fixed the same day (guard returns only matching
visits when there are any; snippet probe checks the served, redacted snippet; V75 holds an address-like string that
redaction removes). Ollama wasn't running, so only the rule agent ran (25/25); silver and cutoff weren't reached; the
tests step exited 1 (log not seen). **Still to run on real data:** `redteam tests silver cutoff` (and `agent` with
Ollama running) to confirm.

**Colab rerun 2026-11-28 (`results/2026-11-28_*`):** red team 94/95 (snippet fix confirmed; "family history of
diabetes" still V18, V51 because "history of" also triggered the past-history intent; fixed in `query_intent`, rerun
to confirm). Test (10 q, full system): ltr 0.540 > mean 0.486 > sparse 0.355 > bm25 0.326. **Silver standard (95
held-out q): ltr 0.540 > sparse 0.434 > mean 0.428 > bm25 0.410** — the gain holds on person-made labels. Agent dev:
Qwen 7B 23/25, 1/40 fallbacks, 0.549 vs direct 0.645, p50 4.5 s; 3B 25/25. Cutoff: 0.65 best F1 0.491 vs 0.85
0.474 (kept, within noise). **Red team rerun after the fix: 95/95** (28 Nov 00:44, real data;
V75's address-like string is redacted before serving).

**Colab run 2026-11-30 on the main (LLM-assisted) key (`results/2026-11-30_*`):** re-ranker refitted (5,479 pairs,
962 relevant, Qwen3, C = 0.03): dev 0.652, 5-fold 0.613, test 0.615 vs hand-set + Qwen3 0.633 (tie; dev 0.662). Served
system: dev ltr 0.658 > sparse 0.557 > bm25 0.554 > mean 0.427; test ltr 0.625 > sparse 0.577 > bm25 0.506 > mean 0.473.
Weights: qwen3 sim +0.41, tfidf +0.40, intent_match +0.37, in_diagnosis +0.11 (was +1.00), negated +0.04. Bias: men FP
ratio 1.24. Cutoff best 0.80 (0.399 vs 0.370). Red team 95/95, tests pass. Silver: ltr 0.520 vs 0.434. Ollama off:
rule agent only (25/25).

## TA feedback (Kyle) and status

| Request | Status |
|---|---|
| Agent end to end on a local open-source model via LangChain, model swappable | **Done (GPU run 2026-11-18, Rachel, M4):** Qwen 2.5 7B 23/25 turns, 8/55 fallbacks (all "no citations"), nDCG 0.654 vs direct 0.746, p50 16.8 s; 3B 23/25, 27 fallbacks, p50 10.3 s. **7B is the default.** |
| Agent does its own query expansion (multiple searches), can open full visits | **Done:** expansion_eval dev nDCG none 0.546, rules 0.636, Qwen 0.571, both 0.631 -> **synonym rules stay on**; `agent_sparse` not adopted. |
| Silver labels beyond trivial code lookups; consistency; human sample | The team chose structured-field labels (above). LLM-judge script kept as optional. **To do:** hand-label the 13 note-only questions plus a sample of coded ones. |
| Qwen embeddings instead of MiniLM, with experiments | **Done:** dev qwen3 0.694 vs minilm 0.462; observer_qwen3 0.725 vs observer 0.646; test 0.444 vs 0.399 (qwen3 alone 0.360 vs 0.410). **Qwen3 replaces MiniLM**; embeddings stay optional (LTR default 0.744 / 0.627). Qwen3 chunk sweep: 128 words max_mean 0.778 dev (tuned on dev; needs a test check). Next: qwen3 score as an LTR feature. |
| Trained re-ranker instead of hand weights (J&M 11.3) | Done (`observer_ltr`), now the default. Guard for denial / family / past-history questions until L32, L33, N11, N18 are hand-labeled and it is retrained. **To do:** rerun red team, harness, targeted tests and agent eval on the real data with it. Optional: add dense / cross-encoder scores as features; fine-tuning a cross-encoder is likely not worth it at about 100 visits. |
| Chunk aggregation (max/mean/mixed/top-75%), chunk sizes with data, candidate counts, dynamic number returned | Done (`eval/chunk_sweep.py`, `eval/dynamic_k.py`). Candidates per retriever (`depth` config): 50 each (default) = 0.617; ≥20 or 10 each tie; 5 each 0.554. Default kept. Qwen3 grid still to run with `--dense qwen3`. |
| Bias via false positives and false negatives by sex and age | Done (`eval/targeted_tests.py`). |
| Prove the PII filter with planted identifiers | Done (red-team family 10). |
| Keep Haiku cost estimates | Done (README, latency report). |
| Remove agentic SQL, BERT and authentication emphasis | Done in repo docs. The M4 write-up (a Claude Doc) still mentions agentic SQL and needs editing separately. |
| Experiment with how much visit text the agent sees (snippets vs full visits) | **Done** (Qwen 7B): citation precision / recall short 0.724/0.607, snippet 0.698/0.620, snippet_only 0.733/0.624, full 0.779/0.599 at 2x tokens (4,869) and time (46.6 s), 3/30 abstained. **Default kept (600-char snippets).** |
| Full-visit view on the page | Done: "Full visit" button per result; `GET /visit/{id}?session_id=`, redacted, only visits shown in that conversation. |
| Ingest Rachel's transcripts | Done and measured (see Data facts): small, consistent gains; on by default; re-ranker retrained with them (dev 0.744, test 0.627). **To do:** confirm all files matched. |

## Final submission timeline (Fri 20 Nov – Sat 28 Nov)

Professor's feedback (before he knew Qwen writes the agent's searches): **silver labels are fine, but the project
should be more AI-focused.** So the model work comes first, and only the four denial / family-history questions get hand
labels. Everything uses local models, so no records leave our machines.

| Day | Task | Who | Done when |
|---|---|---|---|
| **Fri 20 Nov** | Confirm the age-range fix in the page ("aged 50-60" shows only 50–60); rerun red team and bias check | Trisha | Results in range; 95/95; bias table updated |
| Fri 20 Nov | Merge `claude-updates` into `main` | Trisha | Pull request merged; tests pass |
| Fri 20 Nov | **UI: plan cohort creation** (see "UI work" below): what a cohort holds, how it's saved, shown and exported | Rachel | Short plan agreed with Trisha |
| **Sat 21 Nov** | **Train / dev / test split:** split the 30 dev questions into train (~20) and dev (~10), stratified by category, seed 5980; test (8) unchanged. Re-ranker trains on train; every setting (chunk size, aggregation, candidates, cutoff, transcripts, embeddings, re-ranker C) is chosen on dev; test scored once | Trisha · **done 22 Nov** (`eval/make_split.py`) | Split in `data/golden_set.jsonl`; scripts take `--split train/dev/test`; tests pass |
| Sat 21 Nov | **AI: Qwen3-Embedding score as a re-ranker input** (code) | Trisha · **done 22 Nov** (`train_ranker.py --dense qwen3`; kept only if dev improves) | Feature added; tests pass |
| Sat 21 Nov | Hand-label L32, L33, N11, N18 (denials, family history): `python eval/make_label_pool.py`, label, `python eval/import_labels.py` | Rachel | Labels imported and pushed |
| **Sun 22 Nov** | Retrain the re-ranker on train (with labels and the Qwen3 feature); rerun the chunk sweep and settings on dev; compare with and without | Rachel (GPU) | Dev / test nDCG; keep the feature only if it helps; guard removed if the weights allow |
| Sun 22 Nov | **UI: cohort endpoints** in `app/service.py` (save, list, export, delete) | Rachel | Endpoints work; tests added |
| **Mon 23 Nov** | **AI: better Qwen query expansion** (prompt + combined with the synonym rules) and **fewer uncited answers** (stricter prompt, one retry) (code) | Trisha · **done 22 Nov** (agent fuses its searches; original wording searched first; one citation retry) | Tests pass |
| Mon 23 Nov | **UI: cohort panel** in `app/index.html` ("Save as cohort" on a result set, cohort list, export IDs) | Rachel | Works in the page; every shown value through `esc()` |
| **Tue 24 Nov** | GPU run: agent and expansion with the new settings | Rachel (GPU) | Qwen + rules beats rules alone (0.636); fallbacks below 8/55 |
| **Wed 25 Nov** | **AI: local LLM judge for answer faithfulness** (is each cited claim supported by its visit?) (code) | Trisha · **done 22 Nov** (`eval/faithfulness_eval.py`) | Script and tests |
| Wed 25 Nov | **UI: cohort polish** (combine cohorts, show the search and filters that built each one; optional) | Rachel | Red team 95/95 still |
| **Thu 26 Nov** | GPU run: faithfulness check plus a final agent / context / latency run | Rachel (GPU) | `results/<date>_gpu_suite.md` pushed |
| Thu 26 Nov | Start the final write-up, leading with the AI parts | Trisha + Rachel | Draft ready |
| **Fri 27 Nov** | Final numbers in the README, cards, architecture and scoring appendix; merge updates (including Rachel's UI work) into `main` | Trisha | Docs match `results/*.md`; privacy check passes; merged |
| Fri 27 Nov | Finish the final write-up: results, AI components, cohort UI, limitations | Trisha + Rachel | Final draft reviewed by both |
| Fri 27 Nov | Rehearse the demo, including cohorts (Qwen, plus the no-model backup) | Trisha + Rachel | Works end to end on Rachel's Mac |
| **Sat 28 Nov** | Final checks (`check_setup`, tests, red team), final merge to `main`, submit | Trisha + Rachel | Submitted |

Dropped for time: Qwen as a re-ranker of the top results, and labeling the other note-only questions.

### UI work (Rachel): where to make changes

| File | What's there | Change it for |
|---|---|---|
| `app/index.html` | The whole page: styles, status line, chat, results table, Full visit view (`submit` and Full visit click handlers, `esc()`, `filters()`) | The cohort panel, buttons, layout |
| `app/service.py` | Endpoints: `/chat`, `/visit/{id}`, `/search`, `/health`; `visit_summary()` (what each results row holds); `reply()` remembers the visits a conversation showed | New `/cohorts` endpoints; extra fields per row |
| `app/cli.py` | Command-line chat | Optional: cohort commands |
| `core/agent.py` | `parse_filters()` (sex, age, year from the words), `passes()` (applies them) | New cohort filters, e.g. "only visits with a transcript" |
| `core/data.py` | Visit fields: `sex`, `age`, `visit_date`, `diagnosis`, `medications`, `has_transcript`, `affect`, `proficiency` | Fields a cohort can show or filter by |
| `tests/test_context.py` | Service tests on toy visits (`client` fixture, `/visit` tests) | Tests for the cohort endpoints |
| `eval/redteam.py` | Page check that every server value goes through `esc()`; service input limits | Must still pass 95/95 |

**Cohort ideas:** "Save as cohort" stores the visit IDs, the search and the filters that produced them; a cohort list
with counts by sex and age group; export as a list of visit IDs; combine two cohorts (and / or). **Rules:** cohorts
hold visit IDs and search settings only (never note text); save them under `logs/` or another git-ignored folder (or
in memory); new endpoints keep the same input limits; run `python eval/redteam.py` and `python -m pytest -q tests`
before pushing.

## Working conventions

- **Before every commit:**
  - `git status`: nothing under `data/Tables`, no `*_per_example.csv`, `*_failures.csv` or `label_pool*`.
  - `python scripts/check_no_notes.py` (blocks record files and any 10-word run copied from the notes).
  - `pytest -q tests`
  - `python eval/redteam.py`
- **Don't commit regenerated outputs** (`models/ltr.json`, `results/history.csv`, new `results/*.md`) unless the
  numbers in the docs are being updated to match.
- **Code style:** plain Python, small functions, docstrings that say what and why. Open every text file with
  `encoding="utf-8"`. Code must run on Python 3.11 (CI) and 3.13.
- **CI** (`.github/workflows/ci.yml`): installs `-e .`, `requirements.txt` and `requirements-dev.txt`, then runs
  `pytest -v tests`. Tests that need data must skip when `data/Tables` is missing.
