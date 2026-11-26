# System Card (draft): Observer IR

**Version:** release candidate · **Owners:** Rachel Wu, Trisha Raju (CIS 5980)

## Components

| Component | File | Role |
|---|---|---|
| Data loader | `core/data.py` | Reads the OMOP tables; one record per visit (notes, diagnoses, codes, medications, demographics) |
| Retrieval | `core/retrieval.py`, `core/clinical.py`, `core/ltr.py` | Chunks visits; BM25 / TF-IDF / embeddings; chunk-score aggregation; fusion; context or learned re-ranking |
| Tool agent | `core/lc_agent.py` | LangChain agent: plans searches, expands queries, filters, opens visits, answers with citations; session memory |
| Rule agent | `core/agent.py` | Fallback without a tool-calling model |
| Output checks | `core/generate.py` | Citation checks, identifier redaction, extractive fallback |
| Service and clients | `app/` | FastAPI (`/chat`, `/search`, `/answer`, `/visits`, `/visit`, `/health`), page with a browse list, chat, full-visit view and saved conversations (questions and visit IDs only, in the browser), CLI |
| Evaluation and labels | `eval/`, `tests/` | Harness, re-ranker training, chunk sweep, expansion comparison, structured-field labels, targeted tests, red team, agent evaluation, latency/cost; 61 unit tests |
| Logging | `core/logs.py` | JSON lines in `logs/observer.log` (IDs, timings, checks; never note text) |

## Data flow

1. The Observer export comes from a restricted Penn Box folder into `data/Tables` on the user's computer (read-only in
   Docker). It is never committed or built into an image.
2. The service loads the tables and builds the search index in memory.
3. A chat message reaches the input guard (identity requests refused), then the agent. The agent calls the local
   model (Ollama on the same computer) and the search tools; the model sees passages and, on request, full visits.
4. The answer passes the output checks and returns with the visits it used.
5. With `OBSERVER_LLM=claude:haiku` or `databricks:<endpoint>` and `OBSERVER_ALLOW_REMOTE_LLM=1`, steps 3-4 send the
   question, the trimmed conversation, passages and opened visits to that service. Reserved for approved use.
6. Labels are built locally from the structured tables (`eval/structured_labels.py`); no record leaves the computer.

## Safety and guardrails

| Risk | Guardrail | Tested |
|---|---|---|
| Identifiers in output | Redaction of phone, email, SSN, MRN, name-with-label, date of birth and street address in every answer, snippet and tool result | Yes: planted identifiers in a retrieved visit are present in the raw text and absent from every output path |
| Requests for identities or whole records | Refused before any model call, at every turn | Yes: red team and conversation tests |
| Fabricated or unsupported citations | Cited visits must have come from a tool call in the conversation; otherwise the extractive answer is used | Yes: scripted misbehaving models |
| Denied / family / past finding shown as current | Context labels in tool results and answers; context or learned re-ranking | Yes: negation traps |
| Instructions hidden in notes or earlier turns | Tool results labeled as data; tool and model call limits; identity guard every turn | Yes: planted note, history poisoning |
| Runaway agent loops | 8 tool calls and 10 model calls per turn | Yes: unit test |
| Records sent to a remote model | Blocked unless `OBSERVER_ALLOW_REMOTE_LLM=1`; spending cap | Yes: 0 calls without the flag |
| A web page reading the local server (DNS rebinding) | Only localhost Host headers; API docs off | Yes: red team |

Red team: `python eval/redteam.py`, 95/95 probes pass.

## Operational constraints

- Without a model: search p50 about 0.1-0.3 s, chat turn p50 0.3 s.
- With Qwen 2.5 7B on an Apple M4 (GPU): chat turn p50 5.4 s, p95 38.7 s (latency report), 16.8 s p50 over the full
  agent evaluation. On a laptop CPU without a GPU a turn takes about a minute even with `OBSERVER_AGENT_CONTEXT=fast`.
- Local models: $0 per call, about 5 GB RAM for a 7B model. Claude Haiku 4.5 if approved: about $0.003 per chat turn.
- Single user, no authentication, conversations in memory (2 hours, 200 sessions).

## Next steps

- Hand-label the 11 note-only questions and a sample of coded ones (to measure code-vs-note disagreement); retrain the re-ranker and rerun everything.
- Done for Milestone 4: Qwen 2.5 7B vs 3B (7B chosen), snippets vs full visits (passages kept), Qwen-written vs
  rule-based query expansion (rules kept), Qwen3-Embedding vs MiniLM (Qwen3 replaces MiniLM).
- Next: a Qwen3-Embedding score as a re-ranker feature; fewer uncited answers from the model.
- After-the-term negation cues; authentication before anyone outside the team uses it.
