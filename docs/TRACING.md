# Tracing model calls (Langfuse or LangSmith)

Every model call can be traced: the research planner, the mention tagger, the tool agent's loop (each tool call and
its result), the citation retry and the summary writer. A trace shows how long each step took, the token counts and
the model settings, so a slow or wrong turn can be debugged step by step. It is **off by default**.

| Setting | Values |
|---|---|
| `OBSERVER_TRACING` | `off` (default), `langfuse`, `langsmith` |
| `OBSERVER_TRACE_CONTENT` | `off` (default): every question, prompt, visit passage and answer is replaced by `[hidden: N chars]`. `on`: shown |
| Langfuse | `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` (e.g. `http://localhost:3000`) |
| LangSmith | `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` (default `observer-ir`) |

```bash
pip install -r requirements-tracing.txt
```

**Content stays hidden unless the tracer runs on this computer.** `OBSERVER_TRACE_CONTENT=on` takes effect only for
a self-hosted Langfuse at `localhost` / `127.0.0.1`. A hosted tracer (Langfuse Cloud, LangSmith) gets timings,
token counts and the shape of each step, never record text, unless `OBSERVER_ALLOW_REMOTE_LLM=1` (the lab's
approval for records to leave the computer). The same switch adds the question and answer to the local log
(`logs/observer.log`, git-ignored). Turn it on to debug, then off again.

**Self-hosted Langfuse** (Docker): follow Langfuse's self-hosting guide (`docker compose up` from its repository),
open `http://localhost:3000`, create a project and its keys, then:

```bash
export OBSERVER_TRACING=langfuse LANGFUSE_HOST=http://localhost:3000
export LANGFUSE_PUBLIC_KEY=pk-lf-... LANGFUSE_SECRET_KEY=sk-lf-...
export OBSERVER_TRACE_CONTENT=on     # only while debugging
```

`GET /health` reports the tracing status (`"tracing": "langfuse (inputs and outputs hidden)"`). If the package is
missing, the keys are wrong or the tracer is down, the service keeps answering and `/health` says why tracing is off.
Each trace carries the conversation's short ID as its session, so one conversation's turns group together.
