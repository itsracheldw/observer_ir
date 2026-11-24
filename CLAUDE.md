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

## Labels (decided: structured-field silver labels, the same method as earlier versions)

- **Golden set:** `data/golden_set.jsonl` has 51 questions (L01–L33, N01–N18). Each has `split` (dev/test, seed 5980)
  and binary labels (1 = relevant, 0 = not).
- **How labels are made:** `eval/structured_labels.py` encodes the rules. A visit is relevant when its structured
  record shows the concept:
  - an ICD-10 code prefix
  - a medication order (supplies such as pen needles don't count; loop diuretics don't count as blood-pressure drugs)
  - a REFERRAL, immunization or mammogram order
  - blood pressure of 140/90 or higher
- **Checking:** `python eval/structured_labels.py --check` must print "0 previously labeled questions differ". It
  reproduces all 31 original questions exactly. `--write` writes the labels and never overwrites hand labels.
- **Coverage:** 38 questions are labeled (30 dev, 8 test).
  - Labeled by the same method among the newer questions: N03 referrals, N08 vaccines, N09 insomnia, N12 shortness of
    breath, N14 mammogram, N15 headache, N17 opioids.
  - 13 questions have no structured field and are skipped until hand-labeled: L32, L33, N01, N02, N04, N05, N06, N07,
    N10, N11, N13, N16, N18. Hand labels go in with `eval/import_labels.py` (label sheet from
    `eval/make_label_pool.py`).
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
- Agent: rule agent 25/25 conversation turns, single-turn nDCG 0.617.
- Unit tests: 74 pass with data. On GitHub CI (no data) 13 pass and 61 skip.
- Latency: search p50 103 ms, chat turn without a model p50 124 ms.
- Cost if Claude is approved: Haiku 4.5 at $1/$5 per million tokens is about $0.003 per chat turn; Sonnet 5 at
  $2/$10 is about $0.005. Keep these estimates in the docs (Kyle asked).

## Commands (PowerShell)

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt            # + requirements-dense.txt for embeddings / cross-encoder
python scripts\check_setup.py              # notes bc3b04e89390, transcripts matched, 104 visits, re-ranker matches, tool calling
python -m pytest -q tests                  # 74 passed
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

## TA feedback (Kyle) and status

| Request | Status |
|---|---|
| Agent end to end on a local open-source model via LangChain, model swappable | Done (`core/lc_agent.py`). First run with qwen2.5:3b on CPU (fast preset, subset): see above. **To do:** rerun after the follow-up fix; compare 1.5b; full run needs a GPU or an approved endpoint. |
| Agent does its own query expansion (multiple searches), can open full visits | Done in the agent. The search tool still applies the synonym rules underneath. `agent_sparse` (rules off) and `eval/expansion_eval.py` exist. **To do:** run with Qwen and switch the default to `agent_sparse` if it's as good or better. |
| Silver labels beyond trivial code lookups; consistency; human sample | The team chose structured-field labels (above). LLM-judge script kept as optional. **To do:** hand-label the 13 note-only questions plus a sample of coded ones. |
| Qwen embeddings instead of MiniLM, with experiments | Systems added. **To do:** run on the laptop (`pip install -r requirements-dense.txt`, harness and chunk sweep with `--dense qwen3` vs `minilm`). |
| Trained re-ranker instead of hand weights (J&M 11.3) | Done (`observer_ltr`), now the default. Guard for denial / family / past-history questions until L32, L33, N11, N18 are hand-labeled and it is retrained. **To do:** rerun red team, harness, targeted tests and agent eval on the real data with it. Optional: add dense / cross-encoder scores as features; fine-tuning a cross-encoder is likely not worth it at about 100 visits. |
| Chunk aggregation (max/mean/mixed/top-75%), chunk sizes with data, candidate counts, dynamic number returned | Done (`eval/chunk_sweep.py`, `eval/dynamic_k.py`). Candidates per retriever (`depth` config): 50 each (default) = 0.617; ≥20 or 10 each tie; 5 each 0.554. Default kept. Qwen3 grid still to run with `--dense qwen3`. |
| Bias via false positives and false negatives by sex and age | Done (`eval/targeted_tests.py`). |
| Prove the PII filter with planted identifiers | Done (red-team family 10). |
| Keep Haiku cost estimates | Done (README, latency report). |
| Remove agentic SQL, BERT and authentication emphasis | Done in repo docs. The M4 write-up (a Claude Doc) still mentions agentic SQL and needs editing separately. |
| Experiment with how much visit text the agent sees (snippets vs full visits) | Script done (`eval/context_eval.py`: short / snippet / snippet_only / full). **To do:** run with Qwen (needs `ollama serve`). |
| Full-visit view on the page | Done: "Full visit" button per result; `GET /visit/{id}?session_id=`, redacted, only visits shown in that conversation. |
| Ingest Rachel's transcripts | Done and measured (see Data facts): small, consistent gains; on by default; re-ranker retrained with them (dev 0.744, test 0.627). **To do:** confirm all files matched. |

## What to do next (in priority order)

1. **Real-model runs on the laptop:**
   - `agent_eval` across qwen2.5:7b, llama3.1:8b and qwen2.5:3b; pick one with a rationale.
   - `expansion_eval`; decide on `agent_sparse`.
   - latency with the model.
   - embeddings: Qwen3 vs MiniLM.
2. Fix anything those runs expose. Commit to `claude-updates` with a clear message ending in the attribution lines the
   user wants.
3. Run `eval/context_eval.py --llm ollama:qwen2.5:7b` (snippet vs full-visit context) and pick the default.
4. Hand labels: `make_label_pool.py`, label with Rachel, then `import_labels.py`. Retrain the re-ranker and rerun
   `reproduce.ps1`.
5. Update README / MODEL_CARD / SYSTEM_CARD numbers after any rerun. Keep them consistent with `results/*.md`.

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
