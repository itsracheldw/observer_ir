"""Optional tracing of every model call (planner, tool agent, summary writer, mention tagger) with Langfuse or LangSmith.

Off by default. Turn it on with OBSERVER_TRACING=langfuse or OBSERVER_TRACING=langsmith; each LangChain call then
sends a trace: the spans of the agent loop, each tool call, timings, token counts and the model's settings.

Inputs and outputs (questions, prompts, visit text, answers) are HIDDEN unless OBSERVER_TRACE_CONTENT=on: every
string is replaced by "[hidden: N chars]", so a trace shows the shape and timing of a turn without any record text.
Content can be switched on only for a tracer on this computer (a self-hosted Langfuse at localhost / 127.0.0.1), or
for a remote one when OBSERVER_ALLOW_REMOTE_LLM=1 (the lab's approval for records to leave the computer). Use it to
debug, then switch it back off.

    OBSERVER_TRACING          off (default) | langfuse | langsmith
    OBSERVER_TRACE_CONTENT    off (default) | on
    LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST (e.g. http://localhost:3000 for a self-hosted Langfuse)
    LANGSMITH_API_KEY, LANGSMITH_PROJECT (LangSmith is a hosted service: content stays hidden unless allowed)
"""
import os
from functools import lru_cache
from urllib.parse import urlparse

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def mask(data):
    """Every string becomes "[hidden: N chars]"; numbers, booleans and the structure stay (token counts, timings)."""
    if isinstance(data, str):
        return f"[hidden: {len(data)} chars]" if data else data
    if isinstance(data, dict):
        return {k: mask(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [mask(x) for x in data]
    return data


def _backend():
    return (os.getenv("OBSERVER_TRACING") or "off").strip().lower()


def _local(backend):
    if backend == "langfuse":
        host = urlparse(os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or "https://cloud.langfuse.com").hostname
        return host in LOCAL_HOSTS
    return False  # LangSmith is hosted


def content_on(backend=None):
    """True only if content was asked for AND the tracer is on this computer or remote use is approved."""
    backend = backend or _backend()
    asked = (os.getenv("OBSERVER_TRACE_CONTENT") or "off").strip().lower() in ("on", "1", "true", "yes")
    return asked and (_local(backend) or os.getenv("OBSERVER_ALLOW_REMOTE_LLM") == "1")


@lru_cache(maxsize=1)
def _setup():
    """(callback handlers, status text). Never raises: a tracing problem must not stop the service."""
    backend = _backend()
    if backend in ("", "off", "none", "0", "false"):
        return [], "off"
    show = content_on(backend)
    note = "inputs and outputs shown" if show else "inputs and outputs hidden"
    asked = (os.getenv("OBSERVER_TRACE_CONTENT") or "off").strip().lower() in ("on", "1", "true", "yes")
    if asked and not show:
        note += " (content refused: the tracer is not on this computer; set OBSERVER_ALLOW_REMOTE_LLM=1 only with approval)"
    try:
        if backend == "langfuse":
            from langfuse import Langfuse
            from langfuse.langchain import CallbackHandler
            Langfuse(mask=None if show else (lambda *, data, **_: mask(data)))  # the client the handler uses
            return [CallbackHandler()], f"langfuse ({note})"
        if backend == "langsmith":
            from langchain_core.tracers import LangChainTracer
            from langsmith import Client
            client = Client(hide_inputs=None if show else mask, hide_outputs=None if show else mask)
            return [LangChainTracer(client=client, project_name=os.getenv("LANGSMITH_PROJECT") or "observer-ir")], \
                f"langsmith ({note})"
    except Exception as e:  # noqa: BLE001 - package missing or bad keys: run without tracing, say why in /health
        return [], f"off ({backend} failed: {type(e).__name__}: {str(e)[:120]})"
    return [], f"off (unknown OBSERVER_TRACING={backend!r}; use langfuse or langsmith)"


def status():
    return _setup()[1]


def config(name, session=None, **metadata):
    """The `config` for a LangChain invoke: the tracer callbacks, a run name and IDs only (never record text)."""
    handlers = _setup()[0]
    if not handlers:
        return {}
    meta = {k: v for k, v in metadata.items() if isinstance(v, (int, float, bool)) or (isinstance(v, str) and len(v) < 40)}
    if session:
        meta.update({"session": session[:8], "langfuse_session_id": session[:8]})
    return {"callbacks": list(handlers), "run_name": name, "metadata": meta, "tags": ["observer-ir", name]}


def reset():
    """For tests and after changing the settings."""
    _setup.cache_clear()


def log_content(**fields):
    """Question and answer text for logs/observer.log (on this computer, git-ignored), only when
    OBSERVER_TRACE_CONTENT=on: for debugging; by default the log holds IDs, timings and checks only."""
    on = (os.getenv("OBSERVER_TRACE_CONTENT") or "off").strip().lower() in ("on", "1", "true", "yes")
    return {k: v for k, v in fields.items() if v is not None} if on else {}
