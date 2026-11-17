# Architecture and deployment

Observer IR runs on one computer by default: the inference service, the search index and the language model
(Ollama). A remote model (Claude, a Databricks serving endpoint) can be swapped in by one setting, only when approved.

![Architecture](architecture.png)

```mermaid
flowchart LR
    subgraph data["Data (never in git or in an image)"]
        BOX["Penn Box export"] --> TABLES["data/Tables<br/>OMOP CSVs, read-only"]
    end
    subgraph svc["Inference service · app/service.py (FastAPI, 127.0.0.1:8000)"]
        direction TB
        API["/chat · /search · /answer · /visit · /health<br/>Host check, input limits"]
        GUARD_IN["Input guard<br/>identity requests refused, scope warnings"]
        AGENT["Tool agent · core/lc_agent.py (LangChain)<br/>model decides searches, expands queries,<br/>opens visits · session memory (trimmed)"]
        TOOLS["Tools<br/>search_visits(query, filters, offset)<br/>get_visit(id)"]
        RET["Retrieval · core/retrieval.py<br/>BM25 + TF-IDF (+ Qwen3 / MiniLM embeddings)<br/>chunk aggregation · fusion · context or learned re-ranker"]
        GUARD_OUT["Output checks · core/generate.py<br/>citations must come from tools · identifiers redacted<br/>fallback: extractive answer"]
        API --> GUARD_IN --> AGENT
        AGENT <--> TOOLS --> RET
        AGENT --> GUARD_OUT
    end
    TABLES -->|"load once, index in memory"| RET
    AGENT <-->|"chat + tool calls"| LLM["Model<br/>Ollama qwen2.5:7b (local, default)<br/>Claude / Databricks (approved only)"]
    UI["Chat page · CLI"] <-->|HTTP| API
    svc -->|"JSON lines, IDs only"| LOGS["logs/observer.log"]
    EVAL["eval/*.py · scripts/reproduce.*<br/>silver labels · harness · red team"] -->|"same code paths"| RET
```

## Components and interfaces

| Component | File | Interface |
|---|---|---|
| Data loader | `core/data.py` | `load_visits()`: one record per visit; `fingerprint()`: hash of the tables |
| Retrieval | `core/retrieval.py` | `Searcher(corpus, SYSTEMS[name]).search(query, k)` → `[{doc_id, score, chunk, context}]`; `multi_query_search(searcher, queries)` |
| Learned re-ranker | `core/ltr.py` | `candidates(searcher, query)` → feature rows; `Ranker.load("models/ltr.json").rank(rows)` |
| Tool agent | `core/lc_agent.py` | `make_agent(searcher, visits, spec)` → `ToolAgent` or rule `Agent`; `.turn(session, message)` → reply, searches, opened visits, results, checks, fallback, timings, tokens, cost |
| Rule agent | `core/agent.py` | the same `turn()` contract, with rule planning and extractive answers |
| Output checks | `core/generate.py` | `check_answer()`, `redact()`, `extractive_answer()` |
| Service | `app/service.py` | `POST /chat {message, session_id?}`, `DELETE /chat/{id}`, `POST /search`, `POST /answer`, `GET /visit/{id}?session_id=` (full visit, redacted, only visits shown in that conversation), `GET /health` |
| Labels | `eval/structured_labels.py` | `--check` / `--write`: labels from diagnosis codes, orders and vitals (optional LLM-judge cross-check: `eval/silver_label.py`) |

## One chat turn

1. **Input guard.** Requests for identities or whole records are refused before any model call; advice and statistics
   questions get a warning.
2. **Agent loop (LangChain `create_agent`).** The model reads the conversation (trimmed to about 6,000 tokens) and calls
   `search_visits` one or more times. It writes its own query variants (abbreviations, generic and brand names, lay
   terms) and applies sex / age / year filters and paging for follow-ups. It may call `get_visit` for a visit a search
   returned, to read it in full. Limits: 8 tool calls and 10 model calls per turn.
3. **Search tool.** Retrieval returns up to 50 visits; filters apply; results under 85% of the top score are dropped;
   8 per page go back to the model with diagnoses, how the concept is mentioned, and a redacted passage.
4. **Output checks.** Every cited visit must have come from a tool call in this conversation; the answer must cite or
   abstain; identifiers are redacted. A failed check, a model error or a limit falls back to the extractive answer
   from the last search.
5. **Memory and logs.** LangGraph's checkpointer keeps the session's messages; the log records the searches, opened
   visits, checks, timings, tokens and cost (never note text).

## Deployment notes

- **Local only:** the service binds to 127.0.0.1 (Docker publishes 127.0.0.1:8000) and accepts only `localhost` and
  `127.0.0.1` Host headers. API docs pages are off.
- **Two ways to run:**
  - A Python virtual environment with Ollama installed.
  - `docker compose`: an app container plus an Ollama container. Data is mounted read-only.
- **Model choice (`OBSERVER_LLM`):**
  - `ollama:qwen2.5:7b` (default, about 5 GB RAM; tool calling)
  - `ollama:qwen2.5:3b` for 8 GB laptops
  - `ollama:llama3.1:8b`
  - `ollama:gemma2:9b`: no tool calling, so it uses the rule agent
  - `claude:haiku` and `databricks:<endpoint>`, with `OBSERVER_ALLOW_REMOTE_LLM=1` after approval
  - `none`
- **Retrieval choice:**
  - `OBSERVER_SYSTEM=observer_ltr` (default: learned re-ranker, `models/ltr.json`, made by `eval/train_ranker.py`)
  - `observer_sparse` (hand-set weights; the fallback if the trained file is missing)
  - `observer_qwen3` / `observer` (need `requirements-dense.txt`)
- **Not included:** authentication, multiple users, persistent conversations. The public demo is a recorded video,
  because the data is restricted.
