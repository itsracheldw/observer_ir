# System Card (draft): Observer IR alpha

**Version:** Milestone 3 alpha · **Owners:** Rachel Wu, Trisha Raju (CIS 5980)

## Components

| Component | File | Role |
|---|---|---|
| Data loader | `core/data.py` | Reads the OMOP tables; builds one record per visit with notes, diagnoses, codes, medications, demographics |
| Retrieval | `core/retrieval.py`, `core/clinical.py` | Chunks visits, ranks with BM25 / TF-IDF / MiniLM, fuses rankings, expands queries, reranks by mention context |
| Generation | `core/generate.py` | Builds the prompt from the top 5 passages, calls Claude or returns an extractive answer, checks the output |
| Inference service | `app/service.py` | FastAPI: `/health`, `/search`, `/answer`, web page at `/` |
| Clients | `app/index.html`, `app/cli.py` | Web page and command line; both call the service over HTTP |
| Evaluation | `eval/*.py` | Harness, ablations, targeted tests, error analysis |

## Data flow

1. The Observer export lives in a restricted Penn Box folder. A lab-approved team member exports it, and it is
   copied into `data/Tables` on the developer's machine. It is never committed to GitHub.
2. The service loads the tables into memory and builds the search index locally.
3. A question goes from the web page or CLI to the local service, which retrieves the top visits.
4. Extractive mode: the answer is built locally from the retrieved passages. No data leaves the machine.
5. Claude mode: the question and the top 5 passages (up to 350 words each) go to the Anthropic API, and the answer
   comes back. All visits are real, so this happens only when `OBSERVER_ALLOW_REAL_API=1` is set after lab approval.
6. Results and checks are returned to the user. Evaluation runs write aggregate scores to `results/`; per-query
   files that contain record IDs or text are excluded from git.

## Safety and guardrails

| Risk | Guardrail | Tested |
|---|---|---|
| Real records sent to a commercial API | Blocked unless `OBSERVER_ALLOW_REAL_API=1`; falls back to extractive | Yes: 0 API calls in the guard test |
| Fabricated citations | Citations outside the retrieved set are flagged in `checks.invalid_citations` | Yes: planted fake ID caught |
| Denied / family / resolved finding shown as active | Context reranking; system prompt rule; context label shown per visit | Yes: 0/5 denial-only visits in top 5 for "patients with chest pain" |
| Answering when nothing matches | Abstention rule in the prompt; extractive answer abstains with no concept mention | Yes: 3/3 absent conditions |
| Identifiers in output | Regex checks for phone, email, SSN and MRN patterns; de-identified placeholders kept | Yes: 0 of 25 dev answers flagged |

## Operational constraints

- Runs on a laptop CPU. Keyword search over 94 real visits takes about 85 ms (p50, 134 ms p95) per question with reranking;
  index build takes about 1.2 s without MiniLM.
- Claude answers cost about $0.004 each (≈ 2,400 input and 250 output tokens at assumed Haiku 4.5 prices). A full
  150-query evaluation with an LLM judge is estimated at about $19.
- Single-user local alpha: no authentication, no rate limiting, data held in memory.
- The service falls back to `observer_sparse` if MiniLM can't load.

## Mitigations and next steps

- Hand-label pooled real results to replace code-based labels.
- Add after-the-term negation cues and fuzzy matching for typos.
- Hand-label the two negation queries (denied chest pain, no history of diabetes).
- Add drug-class and lay-term synonym groups; route numeric questions to the measurement table.
- Evaluate Claude answers (faithfulness, citation precision) with `eval/targeted_tests.py --llm` once real-data API
  use is approved.
- Add authentication before anyone other than the team uses the service.
