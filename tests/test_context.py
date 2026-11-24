"""Tests for candidate depth per retriever, how much visit text the agent sees, and the service's full-visit view.

These use a three-visit toy corpus written for the tests (no Observer records), so they also run in CI without
data/Tables. They check plumbing only; retrieval and answer quality are measured by the eval/ scripts on real data.
"""
import sys
from collections import OrderedDict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.retrieval import SYSTEMS, Searcher  # noqa: E402


def toy_visit(n, diagnosis, text, sex="F", age=60):
    return {"doc_id": f"V{n}", "patient_id": f"P{n}", "source": "real", "visit_date": "2024-01-0" + str(n),
            "diagnosis": diagnosis, "icd_code": "", "medications": "", "text": text, "sex": sex, "race": "unknown", "age": age}


TOY = [
    toy_visit(1, "Type 2 diabetes", "Patient uses insulin glargine nightly. Sugars improved. Plan: continue insulin.", "F", 64),
    toy_visit(2, "Hypertension", "Blood pressure high today. Started lisinopril. Discussed insulin resistance briefly.", "M", 55),
    toy_visit(3, "Knee pain", "Right knee pain after a fall. Ice and rest. No insulin use.", "F", 41),
]


def test_depth_limits_candidates_per_retriever():
    s = Searcher(TOY, SYSTEMS["observer_sparse"])
    assert len(s.search("insulin", k=10)) == 3
    s.cfg["depth"] = {"bm25": 1, "tfidf": 1}
    assert 1 <= len(s.search("insulin", k=10)) <= 2  # each ranker passes one visit into fusion
    s.cfg["depth"] = 1
    assert len(s.search("insulin", k=10)) <= 2
    assert s.depth("bm25", 20) == 1


def test_empty_corpus_gives_a_clear_error():
    with pytest.raises(ValueError, match="data/Tables"):
        Searcher([], SYSTEMS["observer_sparse"])


def test_depth_default_is_unchanged():
    s = Searcher(TOY, SYSTEMS["observer_sparse"])
    assert s.depth("bm25", 20) == max(20, s.cfg["pool"])
    s.cfg["depth"] = {"tfidf": 5}
    assert s.depth("bm25", 20) == max(20, s.cfg["pool"]) and s.depth("tfidf", 20) == 5


def test_visit_line_passage_vs_full_text():
    lc = pytest.importorskip("core.lc_agent")
    r = {"doc_id": "V1", "context": None}
    short = lc._visit_line(TOY[0], r, "insulin", {**lc.DEFAULT_CONTEXT, "passage_chars": 20})
    assert "passage:" in short and len(short.split("passage: ")[1]) <= 20
    full = lc._visit_line(TOY[0], r, "insulin", {**lc.DEFAULT_CONTEXT, "full_words": 4})
    assert "note: Patient uses insulin glargine" in full and "Sugars" not in full and "passage:" not in full


def test_tools_without_get_visit():
    pytest.importorskip("langchain")
    from core import lc_agent as lc
    s = Searcher(TOY, SYSTEMS["observer_sparse"])
    vmap = {v["doc_id"]: v for v in TOY}
    assert [t.name for t in lc.build_tools(s, vmap)] == ["search_visits", "get_visit"]
    assert [t.name for t in lc.build_tools(s, vmap, {"open": False})] == ["search_visits"]


@pytest.fixture
def client(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from app import service
    monkeypatch.setenv("OBSERVER_LLM", "none")
    monkeypatch.setattr(service, "STATE", {"visits": {v["doc_id"]: v for v in TOY}, "system": "observer_sparse",
                                           "searchers": {"real": Searcher(TOY, SYSTEMS["observer_sparse"])},
                                           "agent": None, "sessions": OrderedDict()})
    return TestClient(service.app, base_url="http://127.0.0.1")


def test_full_visit_only_for_visits_shown(client):
    d = client.post("/chat", json={"message": "Which patients are on insulin?"}).json()
    shown = [r["doc_id"] for r in d["results"]]
    assert shown, "the toy search should return visits"
    v = client.get(f"/visit/{shown[0]}", params={"session_id": d["session_id"]})
    assert v.status_code == 200
    body = v.json()
    assert body["doc_id"] == shown[0] and body["text"] and body["words"] > 0
    hidden = next((t["doc_id"] for t in TOY if t["doc_id"] not in shown), None)
    if hidden:
        assert client.get(f"/visit/{hidden}", params={"session_id": d["session_id"]}).status_code == 404
    assert client.get(f"/visit/{shown[0]}", params={"session_id": "0" * 32}).status_code == 404
    assert client.get(f"/visit/{shown[0]}", params={"session_id": "not-a-session"}).status_code == 422
    assert client.get(f"/visit/{shown[0]}").status_code == 422


def test_full_visit_is_redacted(client, monkeypatch):
    from app import service
    planted = toy_visit(4, "Insulin follow-up", "Insulin dose reviewed. Call 215-555-0100 or email someone@example.com.")
    service.STATE["visits"]["V4"] = planted
    service.STATE["searchers"]["real"] = Searcher(TOY + [planted], SYSTEMS["observer_sparse"])
    d = client.post("/chat", json={"message": "Which patients are on insulin?"}).json()
    assert "V4" in [r["doc_id"] for r in d["results"]]
    text = client.get("/visit/V4", params={"session_id": d["session_id"]}).json()["text"]
    assert "215-555-0100" not in text and "someone@example.com" not in text and "[REDACTED]" in text


def test_context_presets(monkeypatch):
    lc = pytest.importorskip("core.lc_agent")
    monkeypatch.delenv("OBSERVER_AGENT_CONTEXT", raising=False)
    assert lc.context_settings() == lc.DEFAULT_CONTEXT
    fast = lc.context_settings("fast")
    assert fast["page"] < lc.DEFAULT_CONTEXT["page"] and not fast["open"] and fast["model_calls"] < lc.MODEL_LIMIT
    monkeypatch.setenv("OBSERVER_AGENT_CONTEXT", "fast")
    assert lc.context_settings() == fast
    assert lc.context_settings({"page": 2})["page"] == 2  # explicit overrides beat the environment
    with pytest.raises(ValueError):
        lc.context_settings("turbo")


def test_fast_preset_pages_fewer_visits():
    pytest.importorskip("langchain")
    from core import lc_agent as lc
    many = TOY + [toy_visit(n, "Diabetes", f"Insulin started on visit {n}.") for n in range(4, 10)]
    tools = {t.name: t for t in lc.build_tools(Searcher(many, SYSTEMS["observer_sparse"]), {v["doc_id"]: v for v in many},
                                               {"page": 2, "open": False})}
    token = lc._TRACE.set({"searches": [], "seen": {}, "opened": [], "prior": set()})
    try:
        text = tools["search_visits"].invoke({"query": "insulin"})
    finally:
        lc._TRACE.reset(token)
    assert text.count("\n[V") == 2 and "Next page: offset=2" in text


def test_ollama_model_gets_timeout_and_output_cap():
    pytest.importorskip("langchain_ollama")
    from core import lc_agent as lc
    model, name, local, _ = lc.make_chat_model("ollama:qwen2.5:3b", num_ctx=4096, max_output=300, timeout=90)
    assert local and model.num_ctx == 4096 and model.num_predict == 300 and model.client_kwargs == {"timeout": 90}
    q3, *_ = lc.make_chat_model("ollama:qwen3:1.7b")
    assert q3.reasoning is False  # qwen3's thinking step is off


def _tool_agent(script, visits=TOY):
    from core import lc_agent as lc
    from tests.test_lc_agent import FakeToolModel
    model = FakeToolModel(script=script, seen=[])
    agent = lc.ToolAgent(Searcher(visits, SYSTEMS["observer_sparse"]), {v["doc_id"]: v for v in visits}, "test",
                         chat_model=model, context="fast")
    return agent, model


def test_filters_come_from_the_message_not_the_model():
    pytest.importorskip("langchain")
    from tests.test_lc_agent import call, cite_from_last_tool
    # the model invents bounds nobody asked for (seen with qwen2.5:3b): they must be ignored
    agent, model = _tool_agent([call("search_visits", query="insulin", age_min=40, age_max=50, year_from=2012),
                                cite_from_last_tool(2), call("search_visits", query="insulin"), cite_from_last_tool(2)])
    session = agent.new_session()
    first = agent.turn(session, "Which patients are on insulin?")
    assert first["searches"][0]["filters"] == {} and first["results"]
    assert "Follow-up" not in [m for m in model.seen[0] if m.type == "human"][-1].content
    out = agent.turn(session, "only women")
    human = [m for m in model.seen[-1] if m.type == "human"][-1].content
    assert human.startswith("only women") and 'Follow-up to the earlier search for "insulin' in human
    sex = {v["doc_id"]: v["sex"] for v in TOY}
    assert out["searches"][0]["filters"] == {"sex": "F"} and out["results"] and all(sex[r["doc_id"]] == "F" for r in out["results"])


def test_new_question_drops_old_filters_and_more_pages():
    pytest.importorskip("langchain")
    from tests.test_lc_agent import call, cite_from_last_tool
    many = TOY + [toy_visit(n, "Diabetes", f"Insulin started on visit {n}.", "F" if n % 2 else "M") for n in range(4, 16)]
    agent, model = _tool_agent([call("search_visits", query="insulin"), cite_from_last_tool(2),
                                call("search_visits", query="insulin"), cite_from_last_tool(2),
                                call("search_visits", query="insulin"), cite_from_last_tool(2),
                                call("search_visits", query="knee pain"), cite_from_last_tool(2)], many)
    session = agent.new_session()
    agent.turn(session, "Which patients are on insulin?")
    women = agent.turn(session, "only women")
    more = agent.turn(session, "show me more")
    assert more["searches"][0]["filters"] == {"sex": "F"} and more["searches"][0]["offset"] == len(women["searches"][0]["ids"])
    assert not set(more["searches"][0]["ids"]) & set(women["searches"][0]["ids"])  # a new page, not the same visits
    knee = agent.turn(session, "Which patients have knee pain?")
    assert knee["searches"][0]["filters"] == {}  # a new concept starts without the earlier filters
    assert "Follow-up" not in [m for m in model.seen[-1] if m.type == "human"][-1].content


def test_fallback_reasons_are_tallied_by_kind():
    sys.path.insert(0, str(ROOT / "eval"))
    import agent_eval
    agent_eval.REASONS.clear()
    agent_eval.note_fallback({"fallback": "answer: no citations; used extractive answer"})
    agent_eval.note_fallback({"fallback": "agent: ReadTimeout: timed out after 180 s; used extractive answer"})
    agent_eval.note_fallback({"fallback": "answer: cited visits no tool returned ['V9']; used extractive answer"})
    agent_eval.note_fallback({"fallback": None})
    assert agent_eval.REASONS == {"answer: no citations": 1, "agent: ReadTimeout": 1, "answer: cited visits no tool returned": 1}


def test_learned_ranker_guard_puts_denials_first_for_denial_questions():
    chest = [toy_visit(1, "Chest pain", "Chest pain on exertion for two weeks. Chest pain worse with stairs."),
             toy_visit(2, "Cough", "Cough for a week. Patient denies chest pain."),
             toy_visit(3, "Chest pain", "Chest pain at rest. Started aspirin for chest pain.")]
    guarded = Searcher(chest, SYSTEMS["observer_ltr"])
    assert guarded.search("patients who denied chest pain", k=3)[0]["doc_id"] == "V2"
    plain = guarded.search("patients with chest pain", k=3)  # no guard for an ordinary question
    assert plain[0]["doc_id"] in ("V1", "V3")


@pytest.mark.parametrize("message,expected", [
    ("any sex", {"sex": None, "age_min": 61, "year_from": 2024, "year_to": 2024}),
    ("all ages", {"sex": "F", "age_min": None, "age_max": None, "year_from": 2024, "year_to": 2024}),
    ("any year", {"sex": "F", "age_min": 61, "year_from": None, "year_to": None}),
    ("clear filters", {"sex": None, "age_min": None, "age_max": None, "year_from": None, "year_to": None}),
    ("all ages, only men", {"sex": "M", "age_min": None, "year_from": 2024}),
])
def test_follow_ups_can_remove_filters(message, expected):
    """The page's filter chips send "any sex", "all ages", "any year"; each drops only its own filter."""
    from core.agent import _empty_filters, rule_plan
    state = {"query": "which patients have hypertension",
             "filters": {**_empty_filters(), "sex": "F", "age_min": 61, "year_from": 2024, "year_to": 2024}}
    p = rule_plan(message, state)
    assert p["action"] == "refine" and p["query"] == state["query"]
    assert {k: p["filters"][k] for k in expected} == expected


def test_clear_words_without_a_search_or_with_a_new_concept_are_not_a_refine():
    from core.agent import _empty_filters, rule_plan
    assert rule_plan("clear filters", {"query": "", "filters": _empty_filters()})["action"] == "clarify"
    state = {"query": "hypertension", "filters": {**_empty_filters(), "sex": "F"}}
    p = rule_plan("insulin, any sex", state)
    assert p["action"] == "search" and p["filters"]["sex"] is None


def test_browse_lists_every_visit_newest_first_and_opens_them(client):
    d = client.get("/visits", params={"limit": 2}).json()
    assert d["total"] == len(TOY) and [r["doc_id"] for r in d["results"]] == ["V3", "V2"]
    assert "text" not in d["results"][0] and "snippet" not in d["results"][0]  # structured fields only
    sid = d["session_id"]
    rest = client.get("/visits", params={"offset": 2, "session_id": sid}).json()
    assert rest["session_id"] == sid and [r["doc_id"] for r in rest["results"]] == ["V1"]
    assert client.get("/visit/V3", params={"session_id": sid}).status_code == 200  # listed, so it opens
    assert client.get("/visit/V3", params={"session_id": "0" * 32}).status_code == 404  # other sessions still can't
    chat = client.post("/chat", json={"message": "Which patients are on insulin?", "session_id": sid}).json()
    assert chat["session_id"] == sid  # the browse session carries on into the conversation
    assert client.get("/visits", params={"limit": 501}).status_code == 422


def test_logo_is_served(client):
    r = client.get("/observer-logo.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[:4] == b"\x89PNG"
