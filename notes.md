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
- **Synonym rules stay on** under the agent; they beat searches written by Qwen.
- **The agent sees 600-character passages per result** (full visits cost twice as much for little gain).
- **No quiet fallbacks:** a missing re-ranker or missing transcripts give an error message, not a different system.

## How we measure

- **Labels:** a visit is relevant when its structured record shows the concept (an ICD-10 code, a medication order,
  a referral / immunization / mammogram order, or blood pressure ≥ 140/90). Rules are in `eval/structured_labels.py`;
  `--check` must report 0 differences.
- **Questions:** 51 in `data/golden_set.jsonl`; 38 labeled (30 dev, 8 test). 13 that only the notes can answer wait
  for hand labels: L32, L33, N01, N02, N04, N05, N06, N07, N10, N11, N13, N16, N18.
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

## Final submission timeline

Dates assume a final deadline around mid-December; shift the weeks to the real date. Professor's feedback (before he
knew Qwen writes the agent's searches): **silver labels are fine, but the project should be more AI-focused.** So model
work comes first, and only the four denial / family-history questions still need hand labels (for the guard).
Everything uses local models, so no records leave our machines.

| When | Task | Who | Done when |
|---|---|---|---|
| **Week 1** (Nov 19–25) | Confirm the age-range fix in the page ("aged 50-60" shows only 50–60) | Trisha (no model), Rachel (Qwen) | Every result in range; chips show the range |
| Week 1 | Merge `claude-updates` into Rachel's `main` | Rachel | Pull request merged; tests pass on `main` |
| Week 1 | Rerun red team and bias check with the current default | Trisha | 95/95; bias table updated in the README |
| Week 1 | Remove agentic SQL from the M4 write-up | Trisha | Write-up matches the repo |
| **Week 2** (Nov 26 – Dec 2) | **AI: Qwen3-Embedding score as a re-ranker input** (semantic similarity alongside the keyword scores) | Claude Code + Rachel (GPU) | Dev and test nDCG with vs without; keep it if it helps |
| Week 2 | **AI: better Qwen query expansion:** improve the prompt and combine Qwen's searches with the synonym rules inside the agent | Claude Code + Rachel (GPU) | `expansion_eval`: Qwen + rules beats rules alone (0.636) |
| Week 2 | **AI: fewer uncited answers:** stricter answer prompt, one retry when citations are missing | Claude Code + Rachel (GPU) | Fallbacks below 8/55; turns 25/25 |
| Week 2 | Hand-label L32, L33, N11, N18 (denials, family history) | Trisha + Rachel | Imported; re-ranker retrained; guard removed if the weights allow |
| **Week 3** (Dec 3–9) | **AI: Qwen as a re-ranker** for the top 10–20 visits: it reads the question and passage and scores relevance | Claude Code + Rachel (GPU) | nDCG and latency vs the learned re-ranker; keep it only if better |
| Week 3 | **AI: answer quality check with a local LLM judge:** is each cited claim supported by its visit? | Claude Code + Rachel (GPU) | Faithfulness score per model; added to the README |
| Week 3 | Full GPU rerun of the agent, context, expansion and latency steps with the final settings | Rachel | `results/<date>_gpu_suite.md` pushed |
| **Week 4** (Dec 10 – deadline) | Update the README, model card, system card, architecture and scoring appendix with the final numbers | Claude Code + Trisha | Docs match `results/*.md`; privacy check passes |
| Week 4 | Final demo: rehearse the chat page (Qwen and no-model backup) | Trisha + Rachel | Demo script works end to end on Rachel's Mac |
| Week 4 | Final write-up: emphasize the AI parts (Qwen agent, query expansion, re-ranking, embeddings, LLM judge) | Trisha + Rachel | Submitted |

Optional if time allows: label the other note-only questions and a sample of coded ones, to measure how far the
silver labels differ from people's judgements.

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
