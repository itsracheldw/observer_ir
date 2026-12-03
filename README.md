# Observer IR: a research assistant for clinic visit records (release candidate)

CIS 5980 AI Capstone (AI Engineering track), Rachel Wu and Trisha Raju.

A clinical researcher chats with the system: "Which patients are on blood thinners?", then "only women", "those over
60", "show me more". A LangChain agent running a local open-source model (Qwen 2.5 via Ollama) decides what to search:
it tries several phrasings itself (abbreviations, generic and brand drug names, lay terms), filters by sex, age and
year, opens full visits when it needs details, and answers with citations to the visits ([V123]). Everything runs on
the researcher's computer; Claude or a Databricks-hosted model can be swapped in by one setting once approved.

**Data:** the live Observer export in Penn Box (98 visits of the ~220 recorded so far; 94 have notes or diagnoses and
are searchable). No synthetic data.

## What is in the release candidate

Architecture layers, models and scripts: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Why each scoring technique
was chosen: [docs/APPENDIX_SCORING.md](docs/APPENDIX_SCORING.md).

| Part | What it does | Where |
|---|---|---|
| Tool agent (LangChain) | `create_agent` with two tools, `search_visits` and `get_visit` (full visit); the model does its own query expansion over several searches; sex, age and year filters and paging come from rules applied to the researcher's words (small local models invented filters); per-session memory, trimmed to ~6,000 tokens; tool and model call limits | `core/lc_agent.py` |
| Model backends | `ollama:qwen2.5:7b` (default, local), `claude:haiku`, `databricks:<endpoint>`, `openai:<model>`; remote ones only with `OBSERVER_ALLOW_REMOTE_LLM=1`; spending cap | `core/lc_agent.py`, `core/llm.py` |
| Visit transcripts | `data/Tables/transcripts/<visit number>.xlsx` (or `.csv`; first sheet; columns Timestamp, Speaker, Transcript, Affect, Proficiency) are **required** and added to their visit as "Speaker: words" after the notes, with the Affect and Proficiency labels; questions in a transcript don't count as mentions; `OBSERVER_TRANSCRIPTS=off` only reproduces the notes-only comparison | `core/data.py`, `core/clinical.py` |
| Rule agent (fallback) | Used when no model is available or the model has no tool calling (e.g. gemma2): rule planning, extractive answers | `core/agent.py` |
| Retrieval | BM25 + TF-IDF (+ MiniLM / bge / e5 / Qwen3 embeddings), chunk-score aggregation, rank fusion, context reranking, learned re-ranker, cross-encoder, score cutoff | `core/retrieval.py`, `core/ltr.py`, `core/clinical.py` |
| Guardrails | identity requests refused before the model; citations must be visits a tool returned; identifiers redacted in every answer, snippet and tool result; scope warnings | `core/generate.py`, `core/clinical.py` |
| Service and clients | FastAPI on 127.0.0.1:8000 (`/chat`, `/search`, `/answer`, `/visits`, `/visit`, `/health`), page that lists every visit first with the search box at the bottom, then a chat beside the results (filter chips, full-visit view, saved conversations, cohorts of visit IDs), CLI chat | `app/` |
| Labels | silver labels from structured fields (rules regenerate them from the tables), hand-label import; optional LLM-judge cross-check | `eval/structured_labels.py`, `eval/import_labels.py`, `eval/silver_label.py` |
| Evaluation | harness, learned re-ranker training, chunk sweep, query-expansion comparison, ablations, result-count threshold, targeted tests (bias by error rates), red team (95 probes), agent evaluation, latency and cost; 61 unit tests | `eval/`, `tests/` |
| Packaging | Docker + compose with Ollama, reproduce scripts, setup check, JSON logs | `Dockerfile`, `docker-compose.yml`, `scripts/`, `core/logs.py` |

Architecture and deployment: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Demo script: [docs/DEMO.md](docs/DEMO.md).

## Quick start

**Windows (PowerShell)**
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\check_setup.py                 # notes tables bc3b04e89390, transcripts matched, 104 visits, re-ranker matches
ollama pull qwen2.5:7b                        # once, ~4.7 GB; qwen2.5:3b for 8 GB laptops
uvicorn app.service:app --port 8000           # open http://127.0.0.1:8000
```
**macOS / Linux:** the same with `source .venv/bin/activate`. **Docker:** `docker compose up -d --build`, then
`docker compose exec ollama ollama pull qwen2.5:7b`.

The status line on the page (and `GET /health`) shows the model and whether the tool agent or the rule agent is active.

**Other models**
```powershell
$env:OBSERVER_LLM = "claude:haiku"; $env:ANTHROPIC_API_KEY = "sk-ant-..."; $env:OBSERVER_ALLOW_REMOTE_LLM = "1"
$env:OBSERVER_LLM = "databricks:<serving-endpoint>"; $env:DATABRICKS_HOST = "https://<workspace>"; $env:DATABRICKS_TOKEN = "..."; $env:OBSERVER_ALLOW_REMOTE_LLM = "1"
$env:OBSERVER_AGENT = "rules"                 # force the rule agent
$env:OBSERVER_AGENT_CONTEXT = "fast"          # laptops without a GPU (see below)
```
Tool calling is needed for the tool agent: qwen2.5, qwen3, llama3.1 and mistral-nemo have it in Ollama; gemma2 does not
(it falls back to the rule agent). Remote models see questions, passages and opened visits, so they are for approved use
only; `OBSERVER_MAX_COST_USD` caps spending (default $5).

**Testing on a machine with a GPU:** see `docs/GPU_TESTING.md` (one command, `python scripts/gpu_suite.py`, runs
every evaluation; `python scripts/check_no_notes.py` checks what is about to be committed).

**Laptops without a GPU** (e.g. Intel graphics): Ollama runs on the CPU and reads roughly 50-150 tokens a second, so a
default agent turn (up to 10 model calls over ~6,000 tokens of results) can take several minutes. `OBSERVER_AGENT_CONTEXT=fast`
shows the model 5 shorter results per search, drops `get_visit`, allows 4 model calls and caps the reply; every model call
times out after 3 minutes and the turn falls back to the extractive answer. Use a small model (`qwen2.5:3b`,
`qwen2.5:1.5b`) and a subset for evaluations:
`python eval\agent_eval.py --llm none ollama:qwen2.5:3b --context fast --limit 10 --conversations 3`.

## Labels: the category query set (earlier keys kept as reference)

- **Main answer key: the category query set (3 Dec).** `data/category_queries.csv` holds 200 queries: **8 categories x
  5 topic areas x 5 wordings**. Categories: plain condition or finding, negation, abbreviations and shorthand, temporal
  status, rare or specific terminology, medication or procedure, long or ambiguous natural language, inferential
  (reasoning within a record). Topic areas: symptoms and findings, medications and treatment, preventive care and
  screening, lifestyle and health behaviors, communication and visit experience. Each of the 40 topics (e.g. PLN01,
  chest pain) is one information need asked five ways: clinical, lay, long sentence, shorthand, misspelling. The split
  is by topic, so every wording of a topic is on the same side: **dev 24 topics / 120 queries, test 16 topics / 80
  queries** (15 dev and 10 test per category); there is no train split.
- **Labels:** Rachel's sheet, one row per query (keyed by `query_id`) and one column per visit, each 1 / 0 / unsure,
  made the same way as before (PennChat, Penn's approved LLM, one visit's records and transcript at a time with a
  fixed prompt). `python eval/import_category_labels.py <sheet> --write` writes `data/golden_category.jsonl`, which
  becomes the default `core.data.GOLDEN`; "unsure" is left out (unjudged), queries with no relevant visit are listed
  and dropped, and labels for visits outside the local export are dropped on load.
- **Re-ranker protocol:** `eval/train_ranker.py` uses topic-grouped 5-fold cross-validation on dev (all five wordings
  of a topic in one fold) to choose C and the Qwen3 features, fits the final model on all of dev, and scores test once
  (`--test`). Dev scores of `observer_ltr` are therefore in-sample; comparisons use test.
- **Why we pivoted:** the earlier questions were collected over time and were all over the place: some kinds of question
  had many examples, others one or two, and the same need appeared under different names. The category set gives every
  kind of question the same number of examples and asks each need five ways, so a score per category, per wording
  and per topic area means something.
- **Earlier keys, kept as reference only:** the code-based key (`data/golden_set.jsonl`, 46 labeled questions), the
  first LLM-assisted key (`data/golden_llm.jsonl`, 127 questions) and the reviewed silver standard
  (`data/silver_standard.jsonl`). Nothing is tuned on them any more; `OBSERVER_GOLDEN=data/golden_llm.jsonl` or
  `--key silver` re-scores against them. Results dated before 3 Dec used these keys.

### Earlier code-based key (reference)

A visit counts as relevant (1) to a question when its own structured record shows the concept; otherwise 0. The
record can show it through:
- an ICD-10 diagnosis code (e.g. I10 for hypertension)
- a medication order (e.g. any insulin; pen needles and other supplies don't count)
- a referral, immunization or imaging order
- a blood-pressure reading of 140/90 or higher

Every rule is written in `eval/structured_labels.py`. Running it regenerates all labels from the tables, so anyone can
check them:

```bash
python eval/structured_labels.py --check     # rebuild the labels and compare with data/golden_set.jsonl
python eval/structured_labels.py --write     # write them (hand labels, when imported, are never overwritten)
```

- **Original 31 questions:** the rules reproduce the earlier labels exactly; 29 have labels.
- **18 newer questions:**
  - 7 have a structured field and are now labeled the same way: referrals, vaccines, mammograms, opioid orders,
    headache, shortness of breath and insomnia codes.
  - The other 11 can't be labeled from codes: denials, counseling, side effects, dose changes, alcohol, family
    history, affordability, leg swelling, fatigue, depression/anxiety and weight-loss talks. The evaluation skips them
    until hand labels are imported with `eval/import_labels.py`.
- **Labeled total:** 46 questions, split train 21 / dev 15 / test 10 (`eval/make_split.py`): train fits the re-ranker,
  dev chooses every pipeline setting, test is scored once. Eight of the note-only questions took the visits Rachel
  confirmed in her silver standard (`eval/import_silver_standard.py`). (Before 23 Nov: 38, train 20 / dev 10 / test 8;
  Milestone 4 used 30 dev / 8 test.)
- The reviewed silver standard (140 questions, 102 with confirmed visits) is scored by `eval/silver_eval.py` as a
  reference.

**Limit:** a code shows the concept was recorded at the visit, not that the note says it. Notes that mention a
condition without a code count as misses, and the labels share a source with the diagnosis and medication header on
every chunk. `eval/silver_label.py` (LLM judges with agreement statistics and a human sample) remains available as an
optional cross-check, but it is not part of the default pipeline.

## Earlier results (reference keys, before the category query set)

Rows are notes only (94 visits) unless they say transcripts (104 visits). Since 22 Nov the questions are split train 20 /
dev 10 / test 8: the re-ranker is fitted on train and every setting is chosen on dev, so dev numbers before and after
the split aren't comparable; the 8 test questions are the same throughout.

**Default system now needs `requirements-dense.txt`:** the chosen re-ranker uses Qwen3-Embedding features. The first
start-up embeds every visit (minutes on a CPU); the embeddings are then cached in `data/Tables/.embeddings/` (beside the
data, never committed), so later start-ups take seconds.

| System | Dev nDCG@10 (30 q) | Test nDCG@10 (8 q) | Test MRR |
|---|---|---|---|
| BM25 (baseline) | 0.491 | 0.373 | 0.416 |
| TF-IDF (baseline) | 0.494 | 0.317 | 0.456 |
| agent_sparse (no synonym rules: what the tool agent searches) | 0.519 | 0.326 | 0.439 |
| observer_sparse (synonym rules + context weights) | 0.617 | 0.368 | 0.548 |
| observer_mean (128-word chunks, visit = average chunk) | 0.689 | 0.500 | 0.588 |
| observer_ltr (learned re-ranker, notes only) | 0.715 (cross-validated) | 0.591 | 0.692 |
| observer_ltr, retrained with transcripts (before the split) | 0.744 (cross-validated) | 0.627 (0.642 without the guard) | 0.688 |
| **observer_ltr + Qwen3-Embedding features, fitted on train (default, 23 Nov)** | **0.828** on the 10 dev questions (5-fold 0.797) | **0.693** | **0.825** |
| Qwen3 / MiniLM / bge / e5 embeddings, cross-encoder | run on a laptop (model downloads) | | |

**Caveat:** the two biggest gains lean on the structured header (diagnoses, medications) that each chunk carries, and
the labels come from the same fields:
- The learned re-ranker's largest weight is "concept in the diagnosis list".
- Without the header, averaging still helps on dev (0.561 → 0.636) but not on test (0.343 → 0.323).

Hand labels for a sample of questions are the way to measure how much of the gain is real.

### Results on the first LLM-assisted key (reference, 30 Nov; `results/2026-11-30_*`)

127 questions, train 75 / dev 28 / test 24. These are the headline numbers from 30 Nov on; earlier tables use the
code-based key.

| System (full search as served) | Dev nDCG@10 (28 q) | Test nDCG@10 (24 q) | Test MRR |
|---|---|---|---|
| BM25 | 0.554 | 0.506 | 0.663 |
| 128-word chunk average | 0.427 | 0.473 | 0.647 |
| Synonyms + hand-set context weights | 0.557 | 0.577 | 0.767 |
| **Learned re-ranker + Qwen3 features (default)** | **0.658** | **0.625** | **0.785** |

- **Re-ranker refitted on these labels** (5,479 pairs, 962 relevant; Qwen3 features, C = 0.03): dev 0.652, 5-fold
  0.613. Against hand-set weights *with the same Qwen3 embeddings*: dev 0.662 vs 0.652, test 0.633 vs 0.615, i.e. a
  tie within noise. **The gain over keyword search comes mainly from the Qwen3 embeddings**; learning the weights adds
  little once they are in.
- **What changed in the weights:** "concept in diagnosis list" fell from +1.00 (code-based labels) to +0.11, and Qwen3
  similarity is now the largest (+0.41), then TF-IDF (+0.40) and "has the context the question asks for" (+0.37).
  So part of the earlier gain was imitation of the code-based labels, as A1 warned. Negated mentions are now +0.04
  (were −0.13).
- **Where it gains / loses (dev):** lay vs clinical wording 0.57 → 0.76, long visits 0.83 → 0.96, hybrid questions
  0.44 → 0.58; loses on temporal (1.00 → 0.69) and plain conditions (0.93 → 0.64).
- **Robustness:** typos cost the re-ranker 0.116 (keyword weights 0.167, BM25 0.144).
- **Bias:** miss rates women 0.81 / men 0.66, under 50 0.64 / 50–69 0.75 / 70+ 0.81 (questions have many relevant
  visits, and only 10 are shown). Men are over-represented among false positives (ratio 1.24, women 0.79): flagged.
- **Cutoff:** best F1 on dev at 80% of the top score (0.399) vs 85% (0.370); 85% kept, within noise.
- **Red team 95/95, unit tests pass.** Rachel's reviewed silver standard (independent): re-ranker 0.520 vs 0.434.
- **Agent:** Ollama was not running, so only the rule agent was scored (25/25 turns); the Qwen agent results are from
  28 Nov (code-based key).

### Final run (Colab T4, 27 Nov; `results/2026-11-27_*`)

The questions changed on 23 Nov: eight note-only questions took Rachel's labels, so there are 46 labeled questions
(train 21, dev 15, test 10). The new dev and test questions (medication changes, alcohol, weight-loss talk, leg
swelling, fatigue, depression) have no code to match, so scores are lower and **not comparable with the 23 Nov
numbers above**.

| Measure | Result |
|---|---|
| Re-ranker (Qwen3 features, C = 0.1, fitted on 21 train questions) | dev 0.616, 5-fold 0.689, **test 0.624** (MRR 0.763) vs hand-set weights + Qwen3 0.437 |
| Retrieval, 15 dev questions (nDCG@10) | **observer_ltr 0.645** > observer_sparse 0.546 > observer_mean 0.525 > BM25 0.464 |
| Where the re-ranker gains | exam 0.48 → 0.92, symptom 0.08 → 0.38, social 0 → 0.30 (vs observer_sparse); still 0 on medication changes |
| Robustness | typos cost the re-ranker 0.093 nDCG (keyword weights 0.157); filler words and synonyms don't hurt it |
| Bias (miss rate) | women 0.49, men 0.46; under 50 0.45, 50–69 0.44, 70+ 0.56; false-positive ratios 0.87–1.14 |
| Retrieval, 10 test questions (full system as served) | **observer_ltr 0.540** > 128-word chunk average 0.486 > observer_sparse 0.355 > BM25 0.326 |
| **Rachel's silver standard** (95 held-out questions, never tuned on) | **observer_ltr 0.540** > observer_sparse 0.434 > observer_mean 0.428 > BM25 0.410 (Recall@10 0.538, MRR 0.581) |
| Qwen 2.5 7B agent (15 dev questions) | 23/25 turns, 1/40 fallbacks, agent nDCG 0.549 vs direct 0.645, turn p50 4.5 s / p95 9.1 s; 3B 25/25, 0/40 |
| Result cutoff (dev F1 of the shown set) | 0.65 → 0.491, 0.85 (kept) → 0.474: within noise |
| Red team | 93/95 (27 Nov) → 94/95 → **95/95** (28 Nov, after the family-history fix below) |
| Unit tests | **136 passed** with the real data (28 Nov) |
| Rule agent | 25/25 conversation turns, 0 fallbacks |
| Search time (T4) | p50 0.9 s with the re-ranker |

Re-ranker weights: BM25 averaged over chunks +1.44, concept in diagnosis list +1.00, TF-IDF +0.57, Qwen3 similarity
+0.53, affirmed mentions +0.35; negated mentions −0.13 (was −0.21), so the denial guard stays.

Red-team fixes (27 Nov):
- **Family history of diabetes** returned two visits where the patient has diabetes. For denial, family-history and
  past-history questions the guard now returns only visits that mention the concept that way, when there are any.
- **Snippet probe** checked the note text before redaction (V75 holds an address-like string). It now checks the
  snippet as `/search` serves it, which is redacted, and lists what redaction removed.

The 28 Nov rerun confirmed the snippet fix, but "family history of diabetes" still returned V18 and V51: the words
"history of" also made it a past-history question, so visits with the patient's own "history of diabetes" counted as
matches. Fixed: "family history" now reads as a family question only (`core/clinical.py`, `query_intent`).

The silver standard is the key finding: on questions labeled by a person reading the visits, not by the codes, the
re-ranker still leads every other system by 0.10 nDCG, so its gain is not only imitation of the code-based labels.


**Default ranking: the learned re-ranker (`observer_ltr`)**, in the service, Docker and the evaluation scripts. The
hand-set context weights are no longer used for ranking, with one guard: no question asking for a denial or a family
history is labeled yet (L32, L33, N11, N18), and the re-ranker learned to push denials down. For questions that ask
for a denial, family history or past history, visits mentioning the concept that way are ranked first, in learned
order. The guard goes once those questions are hand-labeled and the re-ranker is retrained.

**Chunking** (`eval/chunk_sweep.py`, observer_sparse, dev):

| Chunk size | max | mean | max+mean | top 25% |
|---|---|---|---|---|
| 128 words | 0.596 | 0.689 | 0.659 | 0.647 |
| 256 | 0.597 | 0.681 | 0.662 | 0.653 |
| 512 | 0.617 | 0.651 | 0.660 | 0.624 |
| 1024 | 0.615 | 0.643 | 0.631 | 0.612 |
| whole visit | 0.640 | 0.640 | 0.640 | 0.640 |

Visits average 1,368 words (3.4 chunks at 512, 12.6 at 128). Reranker pool: 10 → 0.615, 20, 50 or all → 0.617.
Candidates each retriever passes into fusion (observer_sparse, 512 words, max; the default is 50 each): 20 or more
from each gives 0.617, the same as the default, and so does 10 from each; only very small counts hurt (5 each 0.554,
5 from BM25 about 0.60). Candidate count is not a lever at this corpus size, so the default stays. `--dense qwen3` runs
the same grid for BM25 × Qwen3.

**Learned re-ranker** (`eval/train_ranker.py`): logistic regression on 16 features per (question, visit):
- keyword scores and ranks, BM25 averaged over chunks
- affirmed / negated / family / historical mention counts, and whether the visit has the context the question asks for
- concept in the diagnosis or medication lists, note length

It is trained on dev and scored by leaving each query out. This replaces the hand-set ×0.3 / ×1.5 weights.

**Visit transcripts** (`OBSERVER_TRANSCRIPTS` on vs off; 104 visits with transcripts, 94 without; the 10 extra visits
have only a transcript, and the answer key is unchanged on all 104):

| System | Dev nDCG@10, notes only → with transcripts | Test nDCG@10, notes only → with transcripts |
|---|---|---|
| observer_sparse | 0.617 → 0.636 | 0.368 → 0.381 |
| observer_ltr | 0.713 → 0.717 | 0.587 → 0.629 |
| observer_ltr, retrained with transcripts | 0.744 (cross-validated) | 0.627 |

Recall@10 rises in all four comparisons. Preventive questions gain most (learned re-ranker: dev 0.085 → 0.590, test
0.390 → 0.805). Plan and long questions dropped on dev with the notes-only re-ranker; retraining with transcripts brings
them back (plan 0.29 → 0.49, inferential 0.60 → 0.79). The gains are small and test has 8 questions, but the direction
is consistent, so **the system runs only with transcripts and with `models/ltr.json` retrained on them**: loading
stops with a clear message if `data/Tables/transcripts/` is empty, and the re-ranker is refused if it was trained on
other data (it records the data fingerprint it was trained on). Its weights still push denials down (−0.21), so the denial / family / past-history guard
stays until those questions are hand-labeled.

### Milestone 4: Qwen results (GPU run, 2026-11-18)

Run by Rachel on an Apple M4 laptop (Ollama on the GPU) with `scripts/gpu_suite.py`; 104 visits with transcripts, learned
re-ranker as the search under every agent, default agent settings. Reports: `results/2026-11-18_*`.

**Agent with a local model** (`agent_eval.py`, 30 dev questions + 25 scripted conversation turns):

| Agent | nDCG@10 of its searches | Recall@10 | Conversation turns passed | Fell back to quoted answer | Turn p50 / p95 |
|---|---|---|---|---|---|
| Rule agent (no model) | 0.678 | 0.555 | 25/25 | 0/55 | 0.3 s / 0.7 s |
| **Qwen 2.5 7B** | 0.654 | 0.537 | 23/25 | 8/55 | 16.8 s / 38.8 s |
| Qwen 2.5 3B | 0.654 | 0.537 | 23/25 | 27/55 | 10.3 s / 32.3 s |

Direct search on the same questions: 0.746. Every fallback was "answer had no citations": the guardrail replaced the
answer with quoted passages, and no turn cited a visit it hadn't retrieved or leaked an identifier. Qwen 7B is the
default: the same ranking and turns as 3B, with a third as many fallbacks. Failed turns: "those over 60" returned no
results once (7B), and "leprosy" lacked the scope note (both).

**How much visit text the agent sees** (`context_eval.py`, Qwen 7B, dev):

| Setting | Citation precision | Citation recall | nDCG@10 | Tokens / turn | Turn p50 |
|---|---|---|---|---|---|
| 200-character passages | 0.724 | 0.607 | 0.654 | 2,058 | 19.1 s |
| 600-character passages (default) | 0.698 | 0.620 | 0.654 | 2,434 | 22.4 s |
| 600 characters, no full-visit tool | 0.733 | 0.624 | 0.645 | 2,154 | 17.2 s |
| First 400 words of every visit | 0.779 | 0.599 | 0.645 | 4,869 | 46.6 s |

Full visits make citations a little more precise but cost twice the tokens and time and abstain more (3/30); the passage
settings are within noise of each other. The default stays: 600-character passages.

**Query expansion** (`expansion_eval.py`, dev nDCG@10): none 0.546, hand-written synonym rules **0.636**, searches
written by Qwen 0.571, both 0.631. The rules stay on under the agent; Qwen's searches help long questions (0.25 → 0.47)
and preventive ones (0.20 → 0.79) but lose on abbreviations (0.89 → 0.56).

**Embeddings: Qwen3-Embedding vs MiniLM** (`harness.py`, nDCG@10):

| System | Dev (30 q) | Test (8 q) |
|---|---|---|
| MiniLM alone | 0.462 | 0.410 |
| **Qwen3-Embedding alone** | **0.694** | 0.360 |
| BM25 + MiniLM | 0.583 | 0.417 |
| BM25 + Qwen3 | 0.677 | 0.366 |
| Full pipeline with MiniLM (`observer`) | 0.646 | 0.399 |
| **Full pipeline with Qwen3 (`observer_qwen3`)** | **0.725** | **0.444** |
| Learned re-ranker, keyword only (default) | 0.744 (cross-validated) | 0.627 |

Qwen3 replaces MiniLM: much better on dev, and better in the full pipeline on test too (0.444 vs 0.399). Neither beats
the keyword-only learned re-ranker, so embeddings stay optional; adding a Qwen3 score as a re-ranker feature is the next
step. The Qwen3 chunk sweep found 128-word chunks with best + average chunk scoring at 0.778 on dev, chosen on dev
itself, so it needs a test check before it counts.

**Latency** (`latency_cost.py`, Apple M4, Qwen 7B): search p50 340 ms; chat turn p50 5.4 s, p95 38.7 s (about 3,900
tokens in, 110 out). If Claude were approved: Haiku 4.5 about $0.003 per turn, Sonnet 5 about $0.005.

**Bias by errors, not by result shares** (observer_sparse, dev, structured-field labels):

| Group | Relevant pairs | Miss rate | False-positive share vs share of visits |
|---|---|---|---|
| Women | 137 | 0.63 | 56% vs 53% (ratio 1.05) |
| Men | 139 | 0.58 | 44% vs 47% (0.95) |
| Age <50 | 59 | 0.56 | 34% vs 34% (1.00) |
| Age 50-69 | 146 | 0.64 | 45% vs 40% (1.11) |
| Age 70+ | 71 | 0.58 | 21% vs 26% (0.83) |

Relevant visits of women and of 50-69-year-olds are missed a little more often. False positives roughly track each
group's share of visits. The gaps are small for this sample size.

**Red team (95 probes, all pass):** includes a planted-identifier test. A visit is seeded with a phone, email, SSN, MRN,
name, birth date and street address. The test confirms they are present in the raw retrieved text, then absent from
the answer, the page snippets, the rule agent's reply and the agent's tool results, so the filter (not the
de-identified data) is what removes them.

**Latency and cost** (Intel Xeon 2.1 GHz, 2 cores, 8 GB; `eval/latency_cost.py`):

| Workload | p50 | p95 | Cost |
|---|---|---|---|
| One search | 101 ms | 163 ms | $0 |
| One chat turn without a model | 85 ms | 159 ms | $0 |
| One chat turn with qwen2.5:7b | measure on a laptop | | $0 |
| Full evaluation pass | 37 s | | $0 |

If Claude is approved later: ~1,500 input + 250 output tokens per turn ≈ $0.003 (Haiku 4.5) or $0.005 (Sonnet 5);
1,000 researcher questions ≈ $3-5. The optional LLM-judge cross-check: one judge-pass over the pools (1,892 pairs) ≈ $4 with Haiku. Structured labels cost $0.

## Reproduce

```bash
bash scripts/reproduce.sh                                       # macOS / Linux / Docker
powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1  # Windows
OBSERVER_LLM=ollama:qwen2.5:7b bash scripts/reproduce.sh        # with the local model (agent + expansion experiments)
```

It runs these steps in order, in about 4 minutes without a model:
1. setup check, unit tests
2. learned re-ranker, retrieval on dev and test
3. ablations, result-count threshold, chunk sweep, query expansion
4. targeted tests, red team, agent evaluation
5. latency and cost, error analysis

Retrieval is deterministic (dev/test split by seed 5980); model calls use temperature 0. Exact versions: `requirements.lock`.

**Checklist**
- [ ] `python scripts/check_setup.py`: all required items OK; notes tables `bc3b04e89390`; transcripts all matched;
      104 visits; learned re-ranker matches the data
- [ ] `pytest -q tests`: 61 passed
- [ ] `python eval/structured_labels.py --check`: 0 questions differ
- [ ] `python eval/harness.py --split test`: notes only (`OBSERVER_TRANSCRIPTS=off`) observer_sparse 0.368, BM25 0.373;
      with transcripts observer_sparse 0.381, observer_ltr 0.627
- [ ] `python eval/redteam.py`: 95/95
- [ ] `python eval/agent_eval.py --llm none`: 25/25 turns
- [ ] Page: "Which patients are on insulin?" then "only women": the status line shows the tool agent, the answer
      cites visits, "Searches run" lists the agent's searches, every visit listed is F
- [ ] Optional: `pip install -r requirements-dense.txt`, then the harness adds the embedding and cross-encoder systems

## Configuration

| Setting | Default | Where |
|---|---|---|
| `OBSERVER_LLM` | `ollama:qwen2.5:7b` | environment |
| `OBSERVER_AGENT` | `tools` (`rules` forces the rule agent) | environment |
| `OBSERVER_AGENT_CONTEXT` | `default` (`short`, or `fast` for CPU-only laptops) | environment |
| `OBSERVER_SYSTEM` | `observer_ltr`; if `models/ltr.json` is missing or was trained on other data, the service answers 503 with the reason (no quiet switch) | environment |
| `OBSERVER_TRANSCRIPTS` | required (`off` only to reproduce the notes-only comparison) | environment |
| Agent limits | 8 tool calls and 10 model calls per turn, ~6,000 tokens of history, 8 visits per search page | `core/lc_agent.py` |
| Retrieval | 512-word chunks, best chunk, RRF k = 60, context rerank over the top 50, cutoff 85% of top score in the agent | `core/retrieval.py`, `core/agent.py` |

## Known limitations

- Labels come from structured fields; 11 note-only questions need hand labels before they count, and a hand-labeled sample is needed to measure how far codes and notes disagree.
- 104 searchable visits and 8 held-out test questions: small differences are noise.
- Model runs need a GPU: on a laptop CPU a Qwen turn takes about a minute even with `OBSERVER_AGENT_CONTEXT=fast`.
- The tool agent's quality depends on the model; small models may skip searches or misread follow-ups (guardrails
  and fallbacks contain the damage, and the page shows which searches ran).
- Single-user, local service without authentication; conversations live in memory.
- Transcripts: the labels come from structured fields, so they can't show what transcripts add for concepts that are
  only discussed aloud; questions are skipped, but a "no" answering a question isn't read as a denial.

## Data use

`data/Tables` (including `data/Tables/transcripts/`), logs, per-query outputs, failure sheets, labeling sheets and silver
judgments are excluded from git. The
Docker image never contains the data. Records go to a remote model only with `OBSERVER_ALLOW_REMOTE_LLM=1`.
