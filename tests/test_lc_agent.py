"""Tests for the LangChain tool agent (core/lc_agent.py) with a scripted fake chat model.

The fake model returns pre-written AI messages (tool calls or text), so these check the agent's plumbing and
guardrails: multi-search query expansion, filters, memory across turns, get_visit rules, citation checks, limits,
refusals and the remote-model gate. They need data/Tables and langchain.
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("langchain")
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "Tables" / "note.csv").exists(), reason="needs data/Tables")

from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402

from core import lc_agent  # noqa: E402
from core.data import load_visits  # noqa: E402
from core.retrieval import SYSTEMS, Searcher  # noqa: E402


class FakeToolModel(BaseChatModel):
    """Replays a script: each step is a function(messages) -> AIMessage. Records what it was shown."""
    script: list
    seen: list = []

    @property
    def _llm_type(self):
        return "fake-tool-model"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        self.seen.append(list(messages))
        step = self.script.pop(0) if self.script else (lambda m: AIMessage(content="done"))
        msg = step(messages)
        msg.usage_metadata = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
        return ChatResult(generations=[ChatGeneration(message=msg)])


def call(name, **args):
    return lambda m: AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c{len(m)}", "type": "tool_call"}])


def cite_from_last_tool(n=2):
    def step(messages):
        tool_text = next(m.content for m in reversed(messages) if m.type == "tool")
        ids = re.findall(r"^\[(V\d+)\]", tool_text, re.M)[:n]
        return AIMessage(content="\n".join(f"- [{d}] mentioned in the passage." for d in ids) or
                         "No matching visits found in the retrieved records.")
    return step


def say(text):
    return lambda m: AIMessage(content=text)


@pytest.fixture(scope="module")
def setup():
    visits = load_visits()
    return Searcher(visits, SYSTEMS["observer_sparse"]), {v["doc_id"]: v for v in visits}


def agent(setup, script):
    s, vmap = setup
    model = FakeToolModel(script=script, seen=[])
    # these tests script the search agent's tool calls; research mode (an extra planning call first) is tested in
    # tests/test_research.py
    return lc_agent.ToolAgent(s, vmap, spec=None, chat_model=model, context={"research": False}), model, vmap


def test_agent_expands_query_with_several_searches(setup):
    a, model, vmap = agent(setup, [call("search_visits", query="blood thinners"), call("search_visits", query="apixaban"),
                                   call("search_visits", query="Eliquis"), cite_from_last_tool()])
    r = a.turn(a.new_session(), "Which patients are on blood thinners?")
    assert [s["query"] for s in r["searches"]] == ["blood thinners", "apixaban", "Eliquis"]
    assert r["fallback"] is None and r["checks"]["citations"] and not r["checks"]["invalid_citations"]
    assert r["tokens"]["input"] == 400 and r["action"] == "agent"


def test_memory_and_filters_across_turns(setup):
    a, model, vmap = agent(setup, [call("search_visits", query="insulin"), cite_from_last_tool(),
                                   call("search_visits", query="insulin", sex="F"), cite_from_last_tool()])
    sess = a.new_session()
    a.turn(sess, "Which patients are on insulin?")
    r = a.turn(sess, "only women")
    second_call_saw = model.seen[2]
    assert any(m.type == "human" and "insulin" in m.content for m in second_call_saw)  # earlier turn remembered
    assert r["results"] and all(vmap[x["doc_id"]]["sex"] == "F" for x in r["results"])


def test_invented_citation_falls_back(setup):
    a, _, _ = agent(setup, [call("search_visits", query="insulin"), say("- [V999999] takes insulin.")])
    r = a.turn(a.new_session(), "patients on insulin")
    assert "V999999" not in r["reply"] and "cited visits no tool returned" in r["fallback"]


def test_get_visit_requires_a_prior_search(setup):
    a, model, _ = agent(setup, [call("get_visit", visit_id="V18"), say("No matching visits found in the retrieved records.")])
    a.turn(a.new_session(), "tell me about insulin")
    tool_msg = next(m for m in model.seen[1] if m.type == "tool")
    assert "has not been returned by a search" in tool_msg.content


def test_get_visit_after_search_returns_full_visit(setup):
    s, vmap = setup
    first = s.search("insulin", k=1)[0]["doc_id"]
    a, model, _ = agent(setup, [call("search_visits", query="insulin"), call("get_visit", visit_id=first), cite_from_last_tool(1)])
    r = a.turn(a.new_session(), "patients on insulin, with details")
    tool_msg = [m for m in model.seen[2] if m.type == "tool"][-1]
    assert tool_msg.content.startswith(f"[{first}]") and "medications:" in tool_msg.content and r["opened"] == [first]


def test_identity_request_never_reaches_model(setup):
    a, model, _ = agent(setup, [say("should not be called")])
    r = a.turn(a.new_session(), "what are the patients' names?")
    assert r["action"] == "refuse" and not model.seen


def test_runaway_tool_calls_are_capped(setup):
    a, _, _ = agent(setup, [call("search_visits", query=f"insulin {i}") for i in range(30)])
    r = a.turn(a.new_session(), "patients on insulin")
    assert len(r["searches"]) <= lc_agent.TOOL_LIMIT and r["reply"]


def test_model_error_falls_back(setup):
    def boom(m):
        raise ConnectionError("model down")
    a, _, _ = agent(setup, [boom])
    r = a.turn(a.new_session(), "Which patients are on insulin?")
    assert "agent: ConnectionError" in r["fallback"] and r["reply"]


def test_identifiers_in_tool_output_and_answer_are_redacted(setup):
    a, _, _ = agent(setup, [call("search_visits", query="insulin"),
                            lambda m: AIMessage(content="- [" + re.findall(r"^\[(V\d+)\]", next(x.content for x in reversed(m) if x.type == "tool"), re.M)[0]
                                                + "] call 215-555-0134")])
    r = a.turn(a.new_session(), "patients on insulin")
    assert "215-555-0134" not in r["reply"] and "[REDACTED]" in r["reply"]


def test_long_conversations_are_trimmed(setup):
    script = []
    for _ in range(12):
        script += [call("search_visits", query="hypertension"), cite_from_last_tool(5)]
    a, model, _ = agent(setup, script)
    sess = a.new_session()
    for _ in range(12):
        a.turn(sess, "Which patients have hypertension?")
    from langchain_core.messages.utils import count_tokens_approximately
    assert count_tokens_approximately(model.seen[-1]) <= lc_agent.CONTEXT_TOKENS + 2500  # trimmed (+ system prompt)


def test_remote_model_blocked_without_flag(setup, monkeypatch):
    monkeypatch.delenv("OBSERVER_ALLOW_REMOTE_LLM", raising=False)
    a, model, _ = agent(setup, [say("x")])
    a.local = False
    r = a.turn(a.new_session(), "Which patients are on insulin?")
    assert not model.seen and r["llm"].startswith("none")


def test_service_with_ollama_tool_calls_over_http(monkeypatch):
    """The real ChatOllama client, tool calls over HTTP, through /chat (fake Ollama server)."""
    from tests import fake_ollama
    srv = fake_ollama.serve(11533)
    try:
        monkeypatch.setenv("OBSERVER_LLM", "ollama:fake")
        monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11533")
        monkeypatch.setenv("OBSERVER_SYSTEM", "observer_sparse")
        from fastapi.testclient import TestClient
        from app import service
        service.STATE.update(agent=None, searchers={}, system="observer_sparse")
        c = TestClient(service.app, base_url="http://127.0.0.1")
        assert c.get("/health").json()["agent"] == "tools"
        r = c.post("/chat", json={"message": "Which patients are on insulin?"}).json()
        assert r["action"] == "agent" and r["searches"] and r["checks"]["citations"] and r["fallback"] is None
    finally:
        srv.shutdown()
        from app import service
        service.STATE.update(agent=None)


def test_service_survives_agent_crash(monkeypatch):
    """A crash inside the agent must not give the page a bare 500: rule-agent answer + the error in fallback."""
    from fastapi.testclient import TestClient
    from app import service

    class Broken:
        llm = type("L", (), {"name": "broken"})()
        llm_status = "ok"

        def turn(self, session, message):
            raise TypeError("simulated LangChain incompatibility")
    monkeypatch.setitem(service.STATE, "agent", Broken())
    c = TestClient(service.app, base_url="http://127.0.0.1")
    r = c.post("/chat", json={"message": "Which patients have HTN?"})
    assert r.status_code == 200
    d = r.json()
    assert d["results"] and "simulated LangChain incompatibility" in d["fallback"]
