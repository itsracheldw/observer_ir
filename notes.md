# Project notes

Team notes for Observer IR: what the project is, the rules we follow, how the system works, what we've measured and
what's left. For setup and full results see the README; for the design see `docs/ARCHITECTURE.md` and
`docs/APPENDIX_SCORING.md`.

## The project

- **Observer IR** is our CIS 5980 AI Capstone project (AI Engineering track, University of Pennsylvania).
- **Team:** Rachel Wu and Trisha Raju. **TA:** Kyle Sullivan. **Data owner:** Dr. Kevin Johnson's lab (Observer).
- **What it does:** a researcher asks about clinic visits in plain language ("Which patients are on blood thinners?",
  then "only women", "over 60", "show me more"). The system searches the visits and answers with citations such as
  `[V123]`. It runs entirely on the researcher's own computer.

## Data and privacy rules

1. **The data stays on our own computers.** The Observer export and the transcripts live in `data/Tables/`, which git
   ignores. Never commit records, CSVs of records or spreadsheets.
2. **No note or transcript text in commits.** Per-example results, failure sheets, label sheets, LLM-judge outputs and
   logs are ignored by git. Reports and docs use visit IDs only.
3. **Check before every commit:** `python scripts/check_no_notes.py` blocks data files, spreadsheets, logs and any run
   of 10 or more words copied from a note or transcript.
4. **No records to remote models without lab / IRB approval.** Claude, Databricks and OpenAI only run with
   `OBSERVER_ALLOW_REMOTE_LLM=1`, with a spending cap (`OBSERVER_MAX_COST_USD`, default $5).
5. **Only the real export, no synthetic data** in the system. (`data/corpus.jsonl` and `eval/retrievers.py` are
   unused leftovers.)
6. **The Docker image never contains the data;** it is mounted read-only.
7. **Docs are short and plain,** written from what the team knows, not web research.

**Approved storage (2026-11-20):** the lab approved keeping the data in a Penn-managed Google Drive (that is how Trisha received it). Colab may be used for GPU runs **only with a Penn-managed Google account**: `colab/observer_ir_colab.ipynb` copies the data from that Drive to the session's temporary disk, pushes only `.md` reports, and deletes the data at the end. Never a personal Google account or a personal Colab.

Note: an earlier commit on `main` (26 Oct) contains the data in its history. Removing it is a decision for the team
and the lab.

## The data

- **104 visits from 101 patients:** 94 with clinic notes, 10 with only a transcript.
- **Tables used:** `visit_occurrence`, `person`, `note`, `condition_occurrence` (ICD-10 codes), `drug_exposure`,
  `procedure_occurrence` (referrals, immunizations, imaging), `measurement` (blood pressure).
- **Transcripts:** one Excel workbook per visit, `data/Tables/transcripts/<visit number>.xlsx`, with columns
  Timestamp, Speaker, Transcript, Affect and Proficiency. They are **required**: without them the system stops and says
  so. Each is added to its visit as "Doctor: … / Patient: …" lines plus a line with its labels. In transcripts,
  questions ("any chest pain?") don't count as mentions.
- **Fingerprints** (`python scripts/check_setup.py`):
  - notes tables `bc3b04e89390`
  - full data with transcripts `dfcb6abf7fd1`
  - loaded records `d1240636846d`: this one matches across machines even when files differ byte for byte, e.g.
    Windows vs Mac line endings
- Visits average about 1,370 words.

## How it works

| Part | File | What it does |
|---|---|---|
| Data | `core/data.py` | One record per visit; fingerprints; stops if the transcripts are missing |
| Search | `core/retrieval.py` | BM25 + TF-IDF on 512-word chunks (each with a diagnosis / medication header), rank fusion, optional Qwen3 embeddings |
| Clinical rules | `core/clinical.py` | Synonyms (26 groups), affirmed / denied / family / past-history labels, refusals, scope notes |
| Learned re-ranker | `core/ltr.py`, `models/ltr.json` | Logistic regression on 16 measurements per question and visit; **the default ranking** |
| Agent | `core/lc_agent.py` | LangChain agent on Qwen 2.5 7B (Ollama); the model picks search words and writes the cited answer |
| Rule agent | `core/agent.py` | Used without a model; quotes matching passages |
| Guardrails | `core/generate.py` | Redacts identifiers; answers must cite visits a search returned, otherwise quoted passages are used |
| Service and page | `app/service.py`, `app/index.html`, `app/cli.py` | Local web service on 127.0.0.1, chat page with a Full visit view, command-line chat |

**Key design decisions:**
- **The learned re-ranker is the default,** retrained with transcripts. It is refused if it was trained on other data.
  For questions about denials, family history or past history, a guard ranks matching mentions first, because those
  questions aren't labeled yet and the re-ranker learned to push denials down.
- **Filters and paging come from rules,** not the model: the small model invented age and year limits.
- **The chat remembers earlier results:** follow-ups use the earlier results. "which of them / do they also / and X?" search the new concept only among the previous results (`narrow`, filters kept; later refinements and paging stay inside that set until a new question); "what about X?" keeps the group; "what medications are they on?" / "their diagnoses" list them for the visits shown (`describe`); "tell me more about V12" summarizes a visit shown in the conversation (`visit`). A new age or year limit replaces the earlier one ("between 60 to 65" after "over 60" = 60-65). Same for the rule agent and the Qwen agent.
- **Synonym rules stay on** under the agent; they beat searches written by Qwen.
- **The agent sees 600-character passages per result** (full visits cost twice as much for little gain).
- **No quiet fallbacks:** a missing re-ranker or missing transcripts give an error message, not a different system.

## How we measure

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

**Earlier keys (reference):**

- **Code-based labels:** a visit is relevant when its structured record shows the concept (an ICD-10 code, a medication order,
  a referral / immunization / mammogram order, or blood pressure ≥ 140/90). Rules are in `eval/structured_labels.py`;
  `--check` must report 0 differences.
- **Questions:** 51 in `data/golden_set.jsonl`; train fits the re-ranker, dev chooses every setting, test is scored once.
  46 labeled since 23 Nov: train 21, dev 15, test 10. Eight questions with no structured field (L32, N01, N05, N06, N07,
  N10, N13, N16) took the visits Rachel confirmed in her silver standard (`eval/import_silver_standard.py`); they keep
  their split. Still unlabeled: L33, N02, N04, N11, N18. Results before 23 Nov used 38 (train 20 / dev 10 / test 8).
- **Reviewed silver standard (23 Nov, reference):** `data/silver_standard.jsonl`, 140 questions from her reviewed document
  (wording + visit IDs only; evidence text left out): 102 with confirmed visits, 16 marked "transcript needed"
  (`partial`), 4 whose evidence is only in the surveys (the system doesn't load them), 18 with none. Labels come from
  a person reading the visits, not the rules, so they test the imitation caveat below. Held out: nothing is fitted or
  tuned on them. `python eval/silver_eval.py` (gpu_suite step `silver`) scores the systems and compares her labels with
  the rule labels for 18 shared concepts (Jaccard 1.00 for type 2 diabetes and blood thinners; 0.29 for uncontrolled
  hypertension, where the rules use one BP reading ≥ 140/90 and she required high BP while on medication).
- **Caveat:** labels and the chunk header both use diagnoses and medications, so part of any gain may be imitation.
  The re-ranker's biggest weight is "concept in diagnosis list". A hand-labeled sample will measure it.
- **Main score:** nDCG@10, plus Recall@10, MRR and P@10. Why each was chosen: `docs/APPENDIX_SCORING.md`.

## Results

**Search** (nDCG@10):

| System | Dev (30 q) | Test (8 q) |
|---|---|---|
| BM25 | 0.491 | 0.373 |
| Synonyms + hand-set weights (`observer_sparse`), notes only | 0.617 | 0.368 |
| Learned re-ranker, notes only | 0.715 | 0.591 |
| **Learned re-ranker with transcripts (default)** | **0.744** | **0.627** |
| BM25 + Qwen3-Embedding pipeline | 0.725 | 0.444 |
| BM25 + MiniLM pipeline | 0.646 | 0.399 |

- **Transcripts help a little and consistently:** recall rose in every comparison; preventive questions gained most.
- **Chunking:** averaging chunk scores beats the best chunk on dev (0.689 vs 0.596 at 128 words).
- **Candidates per retriever:** 50 (the default) is as good as any.

**Milestone 4, Qwen** (GPU run on an Apple M4, 18 Nov):
- **Agent:** Qwen 2.5 7B passed 23/25 conversation turns; 8 of 55 turns fell back to quoted passages because the
  answer had no citations; about 17 s per turn. Qwen 2.5 3B: 23/25 with 27 fallbacks. **7B is the default.**
- **Snippets vs full visits:** citation precision 0.70 vs 0.78, but full visits double the tokens and time.
- **Query expansion:** synonym rules 0.636 vs Qwen's own searches 0.571.
- **Embeddings:** Qwen3-Embedding beats MiniLM (dev 0.694 vs 0.462) and replaces it; embeddings stay optional.
- **Latency:** search about 0.3 s; chat turn 5.4 s typical, 38.7 s slow end (M4).
- **Cost if Claude were approved:** about $0.003 per turn (Haiku 4.5), $0.005 (Sonnet 5).

**Other checks:**
- Red team 95/95, including planted identifiers that must never appear in any output.
- Rule agent 25/25 conversation turns.
- **Bias** (miss rate): women 0.63 vs men 0.58; ages 50–69 0.64.

## TA feedback and status

| Request | Status |
|---|---|
| Agent on a local open-source model via LangChain, swappable model | Done; Qwen 2.5 7B measured on a GPU |
| Agent does its own query expansion and can open full visits | Done; synonym rules kept (they score higher) |
| Labels beyond code lookups, consistency, a human sample | Structured-field labels chosen; LLM-judge script kept as optional; **hand labels to do** |
| Qwen embeddings instead of MiniLM | Done; Qwen3 replaces MiniLM |
| Trained re-ranker instead of hand weights | Done; the default |
| Chunk aggregation, chunk sizes, candidate counts, result count | Done |
| Bias through false positives and misses | Done |
| Prove the identifier filter with planted identifiers | Done |
| Keep Haiku cost estimates | Done |
| Remove agentic SQL, BERT and authentication emphasis | Done in the repo; **the M4 write-up still mentions agentic SQL** |
| How much visit text the agent sees | Done; passages kept |
| Full-visit view on the page | Done |
| Transcripts | Done; required |

## Latest results (Colab, 23 Nov, after the train / dev / test split)

| Measure | Result |
|---|---|
| Re-ranker with Qwen3-Embedding features (fitted on train, chosen on dev) | dev 0.828, 5-fold 0.797, **test 0.693** (was 0.627) |
| Qwen 7B agent | 22/25 conversation turns; **1 of 35** answers fell back (was 7 of 55) |
| Query expansion | Qwen + rules **0.793** > rules 0.747 > Qwen alone 0.680 |
| Faithfulness (local judge) | 68% of 66 cited claims supported, 18% partly, 14% not |
| Chat turn | 2.4 s typical on a T4 |

Fixed after this run: refinements search the earlier concept; "no visit mentions it" abstains with a warning;
embeddings are cached so the service starts in seconds after the first time. The default system now needs
`pip install -r requirements-dense.txt`. Still to run: retrieval, cutoff, red team, bias, and Rachel's silver
standard (Colab `STEPS = "setup retrieval silver cutoff redteam bias agent"`).

**Rachel's UI merged into `claude-updates` (26 Nov):** browse all visits first, two-pane chat with visit cards,
removable filter chips ("any sex" / "all ages" / "any year"), History and Cohorts (visit IDs only, in the browser),
`/visits` endpoint and the Observer logo. Works with the chat memory: "what medications are they on?" and
"tell me more about V12" show their visits in the results pane.

## Results on the first LLM-assisted key (reference, 30 Nov; `results/2026-11-30_*`)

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

## Final run (Colab T4, 27 Nov; `results/2026-11-27_*`)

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

## Running it

Windows (PowerShell):

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt            # add requirements-dense.txt for embeddings
python scripts\check_setup.py              # every line should be OK
python -m pytest -q tests
python eval\redteam.py                     # 95/95
$env:OBSERVER_LLM = "ollama:qwen2.5:7b"
uvicorn app.service:app --port 8000        # open http://127.0.0.1:8000
```

- **Ollama** must be running with `qwen2.5:7b` pulled (`qwen2.5:3b` on 8 GB laptops).
- **On a laptop without a GPU:** set `OBSERVER_AGENT_CONTEXT=fast`, and run evaluations on a subset
  (`--limit 10 --conversations 3`).
- **Full Qwen evaluation on a GPU machine:** `docs/GPU_TESTING.md`.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `OBSERVER_LLM` | `ollama:qwen2.5:7b` | Agent model; `none` = rule agent |
| `OBSERVER_SYSTEM` | `observer_ltr` | Search system |
| `OBSERVER_TRANSCRIPTS` | required | `off` only to reproduce the notes-only comparison |
| `OBSERVER_AGENT` | `tools` | `rules` forces the rule agent |
| `OBSERVER_AGENT_CONTEXT` | `default` | `short`, or `fast` for laptops without a GPU |
| `OBSERVER_ALLOW_REMOTE_LLM`, `OBSERVER_MAX_COST_USD` | off, $5 | Remote models, only after approval |

## Working conventions

- **Before committing:** `git status` (no data, logs or per-example files), `python scripts/check_no_notes.py`,
  `python -m pytest -q tests`, `python eval/redteam.py`.
- **Regenerated outputs** (`models/ltr.json`, `results/history.csv`, new reports): commit them only when the doc
  numbers are updated to match.
- **Code:** plain Python, small functions, docstrings that say what and why, `encoding="utf-8"` for every text file,
  Python 3.11 and 3.13.
- **CI** runs the tests without data, so tests that need data skip.
