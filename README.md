# Observer IR: clinical visit search with cited answers (Milestone 3 alpha)

CIS 5980 AI Capstone (AI Engineering track), Rachel Wu and Trisha Raju.

A researcher types a question ("patients on insulin", "former smokers"). The system finds the Observer clinic visits
that answer it and, optionally, has Claude write a short answer that cites those visits.

**Development path:** retrieval-augmented generation. Milestone 3 improves retrieval beyond the Milestone 2
baselines (clinical query expansion, context-aware reranking, rank fusion), adds Claude answer generation with
guardrails, and serves it all through an inference service with a web page and a command-line client.

**Data:** live Observer data only. Every visit, query and label comes from the Observer export; no synthetic data
is used.

## What changed since Milestone 2

| Area | Milestone 2 | Milestone 3 |
|---|---|---|
| Data | 30 hand-written sample visits | Live Observer export: 94 visits from 93 patients (about 20% of the data we can access) |
| Queries | 24 hand-written queries, graded 0/1/2 | 33 queries; 31 labeled from structured live fields (diagnosis codes, medication orders, vitals), binary relevance (0/1); 2 negation queries awaiting hand labels |
| Retrieval | BM25, TF-IDF, MiniLM baselines | + synonym/abbreviation expansion, + negation/family/history reranking, + reciprocal rank fusion |
| Answers | none | Claude Haiku 4.5 with citations, or an extractive answer with no API call |
| App | none | FastAPI inference service, web page, CLI |
| Evaluation | harness + error analysis | + ablations, robustness, subgroup recall, safety checks, latency and cost |

## Layout

```
core/                shared by everything below
  data.py            loads data/Tables into one record per visit (notes, diagnoses, codes, meds, demographics)
  clinical.py        synonym/abbreviation expansion; labels each mention affirmed / negated / family / historical
  retrieval.py       Searcher + named systems (bm25, tfidf, minilm, hybrid, observer, observer_sparse)
  generate.py        Claude answers with guardrails, extractive fallback, cost accounting
app/
  service.py         FastAPI inference service: /health, /search, /answer, and the web page at /
  index.html         the web page
  cli.py             command-line client that calls the service
eval/
  harness.py         load -> run -> score -> report, any named system
  metrics.py         P@10, Recall@10, MRR, nDCG@10
  ablation.py        one-change-at-a-time comparisons
  targeted_tests.py  robustness, subgroup recall, safety, latency and cost
  error_analysis.py  failing queries into a sheet for hand tagging
data/
  Tables/            the live Observer export, unchanged (labs split in two to stay under 25 MB); not committed
  golden_set.jsonl   33 queries with labels from live structured fields
MODEL_CARD.md, SYSTEM_CARD.md
results/             timestamped outputs of every run, plus history.csv
```

## Setup

```bash
pip install -r requirements.txt
```

Put the Observer export in `data/Tables/`. MiniLM downloads about 90 MB from Hugging Face on first use. Without it,
everything still runs: systems that need MiniLM are skipped, and the service falls back to `observer_sparse`.

## Run the alpha end to end

```bash
uvicorn app.service:app --port 8000                       # 1. start the inference service (repo root)
open http://127.0.0.1:8000                                # 2a. web page
python app/cli.py "patients on insulin"                   # 2b. command line, in another terminal
python app/cli.py "former smokers" --search-only --k 3
```

Expected output format (note excerpts replaced with `…` here, since they come from real records):

```
system: observer_sparse | source: real | retrieval: 152.4 ms | answer: extractive 0.005 s | tokens in/out: 0/0 | cost: $0.0
note: Real records are not sent to the API without OBSERVER_ALLOW_REAL_API=1; used extractive mode.

Top visits for "patients on insulin" (how the concept is mentioned in each):
- [V66] (affirmed) …
- [V9] (affirmed) …
- [V18] (negated) …
- [V47] (affirmed) …
- [V19] (affirmed) …

checks: citations=['V18', 'V19', 'V47', 'V66', 'V9'] invalid=[] abstained=False pii=[]

rank  visit      date        context                                   diagnosis
   1  V66        …           affirmed=5, negated=3                     …
```

**User flow:** type a question, choose an answer mode, then read a short cited answer and the ranked visits. Each
visit shows how the condition is mentioned (affirmed, negated, family, historical), the diagnosis, and the passage.

**Inference service:** a local FastAPI process. On first request it loads `data/Tables`, builds the search index, and
keeps it in memory. `/search` returns ranked visits; `/answer` adds the generated answer, token counts, cost and
guardrail checks. The web page and CLI only call these endpoints.

**Claude answers.** All data is real, so Claude is only called when both `ANTHROPIC_API_KEY` and
`OBSERVER_ALLOW_REAL_API=1` are set, the second only after lab approval. Until then every answer is extractive and
nothing leaves the machine. Default model: `claude-haiku-4-5-20251001` (override with `OBSERVER_LLM_MODEL`).

## Queries and labels

`data/golden_set.jsonl` holds 33 queries. Each records `label_source`, the structured rule that produced its labels,
so labels never come from the note text the system searches. Relevance is binary: a visit is 1 if it meets the
query's full rule (e.g. hypertension code AND a BP reading >= 140/90 for "not controlled") and 0 otherwise; there is
no partial credit.

| Category | Queries | Labels from |
|---|---|---|
| plain | hypertension, type 2 diabetes, prediabetes, hypothyroidism, obesity, knee pain, sleep apnea | ICD-10 codes |
| abbreviation | HTN, T2DM, GERD, HLD, COPD, OSA, CAD | ICD-10 codes |
| medication | metformin, insulin, statin, levothyroxine, GLP-1, blood thinners, colon cancer screening | medication orders (screening: ICD Z12.11) |
| temporal | former smokers, history of heart attack / blood clots / stroke | personal-history ICD codes (Z87.891, I25.2, Z86.718, Z86.73) |
| inferential | BP elevated at the visit, hypertension not controlled, uncontrolled diabetes | measurement table (BP >= 140/90), codes |
| long questions | thyroid medicine, blood-sugar injections, blood pressure medications | medication orders, codes |
| negation | denied chest pain, no history of diabetes | **not labeled yet**: structured fields can't show a documented denial; the harness skips them |

Within each category, one query is held out as test (seed 5980): 25 dev, 6 test.

## Configuration

| Setting | Value | Where |
|---|---|---|
| Chunks (keyword rankers) | 512 words, 64 overlap; diagnosis, ICD codes, medications and date prepended | `core/retrieval.py` |
| Chunks (MiniLM) | 180 words (the model reads about 256 tokens) | `dense_chunk_words` |
| Fusion | reciprocal rank fusion, k = 60, over each method's top 50 visits | `RRF_K`, `pool` |
| Expansion | 26 synonym groups; synonyms built from boilerplate words (blood, pressure, BMI, A1c, ...) are not added to the keyword query | `core/clinical.py` |
| Reranking | top 50 visits: x0.3 if the concept is only negated, family or historical; x1.5 when the query asks for that context | `context_factor` |
| Generation | top 5 passages, 350 words each, temperature 0, max 400 output tokens | `core/generate.py` |
| Systems | `observer` = BM25 + MiniLM + expansion + rerank; `observer_sparse` = BM25 + TF-IDF + expansion + rerank | `SYSTEMS` |

Nothing is trained. Retrieval is deterministic, splits use seed 5980, and each summary file records the configs it
ran. Run `pip freeze > requirements.lock` to pin versions.

## Evaluation

```bash
python eval/harness.py                 # all systems, dev queries
python eval/harness.py --split test    # held-out test queries (milestones only)
python eval/ablation.py
python eval/targeted_tests.py
python eval/error_analysis.py
```

### Results (live data, nDCG@10 unless noted)

| System | Dev (25 queries) | Test (6 queries) |
|---|---|---|
| BM25 (M2 baseline) | 0.510 | 0.437 |
| TF-IDF (M2 baseline) | 0.513 | 0.358 |
| **observer_sparse** (M3) | **0.645** | **0.426** |
| minilm, hybrid, observer | run locally | run locally |

Metrics use binary relevance: nDCG@10 with gain 1 per relevant visit, MRR at the first relevant visit.

On dev queries, observer_sparse raises Recall@10 from 0.459 to 0.581 and MRR from 0.701 to 0.803; abbreviations go
from 0.49 to 0.90 and medications from 0.45 to 0.57. **On the 6 held-out test queries it does not beat BM25
(0.426 vs 0.437)**, though MRR improves (0.47 to 0.56). Most test
queries name concepts the synonym list doesn't cover (sleep apnea, COPD, blood clots), so expansion can't help, and
the one inferential test query (uncontrolled hypertension) got worse (0.17 to 0.00). The dev gains come mainly from
abbreviations and medication names that the synonym list knows.

### Ablations (dev queries)

| ID | Change (A → B) | nDCG@10 | Biggest category effect |
|---|---|---|---|
| A1 | + context reranking (on BM25 + expansion) | 0.612 → 0.632 | temporal 0.28 → 0.37 |
| A2 | + query expansion (on BM25 + rerank) | 0.552 → 0.632 | abbreviation 0.58 → 0.88, medication 0.46 → 0.60; plain 0.87 → 0.75 |
| A3 | BM25 chunks 512 → 200 words | 0.510 → 0.499 | temporal 0.28 → 0.49 but medication 0.45 → 0.34 |
| A4 | + TF-IDF fusion | 0.632 → 0.645 | long questions 0.10 → 0.17 |
| A5 | MiniLM chunks 512 → 180 words | run locally | |
| A6 | sparse partner → MiniLM in the full system | run locally | |

### Targeted tests

| Test | BM25 | observer_sparse |
|---|---|---|
| Typo in the key word (nDCG change) | −0.194 | −0.242 |
| Filler words ("can you please find … thanks") | −0.246 | −0.147 |
| Synonym swap (e.g. HTN ↔ hypertension) | −0.057 | −0.004 |
| Denial-only visits in top 5 for "patients with chest pain" | 0/5 | 0/5 |
| Abstains on absent conditions (leprosy, Kawasaki disease, scurvy) | 3/3 | 3/3 |
| Identifier-like strings in answers (25 dev queries) | 0 | 0 |
| Planted invalid citation caught; real data blocked from API | pass | pass |

**Subgroups.** Recall@10 of relevant visits for observer_sparse: women 0.41 vs men 0.50; age <50 0.59, 50–69 0.39,
70+ 0.48. Broad queries (30 hypertension visits) cap recall and the groups overlap with those queries, so these gaps
need re-checking on the full data before drawing conclusions.

### Latency and cost

| Workload | Assumptions | Cost | Time |
|---|---|---|---|
| One question, extractive | 94 visits, observer_sparse, laptop CPU | $0 | search p50 85 ms, p95 134 ms |
| One question with Claude (after approval) | prompt ≈ 2,400 tokens (measured from our prompts), 250-token answer, $1/M in, $5/M out | ≈ $0.004 | search + API latency (not measured) |
| Full evaluation | 150 queries × 4 systems answered + LLM judge on 30 pooled results × 2 runs | ≈ $19 | ~9,600 API calls |
| Re-index 2,000 visits | build time scaled linearly from 94 visits | $0 | ≈ 26 s for observer_sparse |

Prices are assumptions from our Milestone 1 budget; set `OBSERVER_PRICE_IN` and `OBSERVER_PRICE_OUT` to update.

### Error analysis (observer_sparse, dev)

| What fails | Example | Why | Next |
|---|---|---|---|
| Drug classes and lay terms | "patients on blood thinners" and "history of heart attack" score 0; "GLP-1" 0.43 | Notes say apixaban/Eliquis, MI, Ozempic; no synonym group for the class | Build drug-class groups from the medication orders |
| Numeric conditions | "blood pressure elevated at the visit" 0.27 | Needs BP values; text search can't compare numbers, and de-identification garbles BP digits | Query the measurement table directly (structured filter or SQL extension) |
| Prediabetes vs diabetes | V18 (type 2 diabetes) ranks 3rd for "prediabetes" (0.88 → 0.45) | "pre-diabetes" splits into "pre" + "diabetes" | Treat prediabetes as its own concept |
| Wordy questions | "what blood pressure medications were patients with hypertension prescribed?" 0.11 | Generic words dilute the key terms | Extract the concept before searching |
| Labels miss correct visits | some top results discuss a condition the visit didn't code | Labels come from codes and orders | Hand-label pooled results |

## Known limitations

- Labels are proxies from structured fields; negation has no labels yet.
- Only about 20% of the live data is loaded; 31 labeled queries (6 test).
- Gains on held-out test queries are not yet shown; the synonym list covers only part of the vocabulary.
- Context labels are rule-based and miss negation after the term.
- Claude answers can't be evaluated until real-data API use is approved.
- Local, single-user service with no authentication.

## Data use

`data/Tables` holds the live Observer export and is excluded from git, as are per-query outputs and failure sheets.
Real records are not sent to commercial APIs without lab approval, and examples in this README omit note text.
