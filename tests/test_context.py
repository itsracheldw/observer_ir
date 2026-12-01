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


def needs_ranker_packages():
    """Skip when the committed re-ranker uses embeddings (models/ltr.json "dense") and sentence-transformers is missing
    (CI installs only requirements.txt)."""
    import importlib.util
    import json
    spec = json.loads((ROOT / "models" / "ltr.json").read_text(encoding="utf-8"))
    if spec.get("dense") and importlib.util.find_spec("sentence_transformers") is None:
        pytest.skip("the committed re-ranker uses embeddings: pip install -r requirements-dense.txt")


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
    assert [t.name for t in lc.build_tools(s, vmap, "basic")] == ["search_visits", "get_visit"]
    assert [t.name for t in lc.build_tools(s, vmap, {"open": False, "research": False})] == ["search_visits"]
    assert [t.name for t in lc.build_tools(s, vmap)][2:] == ["find_cohort", "combine_cohorts", "profile_cohort",
                                                              "compare_cohorts", "cohort_evidence"]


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
    needs_ranker_packages()
    chest = [toy_visit(1, "Chest pain", "Chest pain on exertion for two weeks. Chest pain worse with stairs."),
             toy_visit(2, "Cough", "Cough for a week. Patient denies chest pain."),
             toy_visit(3, "Chest pain", "Chest pain at rest. Started aspirin for chest pain.")]
    guarded = Searcher(chest, SYSTEMS["observer_ltr"])
    denied = guarded.search("patients who denied chest pain", k=3)
    assert [r["doc_id"] for r in denied] == ["V2"]  # only the visit that records the denial, no padding
    plain = guarded.search("patients with chest pain", k=3)  # no guard for an ordinary question
    assert plain[0]["doc_id"] in ("V1", "V3")


AGE_CASES = {
    "visits aged 50-60": (50, 60), "patients aged 50 to 60": (50, 60), "ages 50-60": (50, 60),
    "50 to 60 year olds": (50, 60), "50-60 yo": (50, 60), "between the ages of 50 and 60": (50, 60),
    "patients in their 50s": (50, 59), "over 50 and under 60": (51, 59), "aged 50": (50, 50),
    "women aged 50-60 on insulin": (50, 60),
}


@pytest.mark.parametrize("message,bounds", AGE_CASES.items())
def test_age_ranges_are_read(message, bounds):
    from core.agent import parse_filters
    f = parse_filters(message)
    assert (f.get("age_min"), f.get("age_max")) == bounds


def test_year_ranges_and_non_ages():
    from core.agent import parse_filters
    assert parse_filters("visits in 2020-2024") == {"year_from": 2020, "year_to": 2024}
    assert parse_filters("from 2021 to 2023") == {"year_from": 2021, "year_to": 2023}
    assert parse_filters("bp 120-140") == {}  # a reading, not an age range


def test_age_range_follow_up_refines_and_filters_results():
    from core.agent import Agent
    agent = Agent(Searcher(TOY, SYSTEMS["observer_sparse"]), {v["doc_id"]: v for v in TOY}, llm="none")
    session = agent.new_session()
    agent.turn(session, "Which patients are on insulin?")
    for msg in ("only those aged 50-60", "in their 50s"):
        out = agent.turn(session, msg)
        assert out["action"] == "refine" and out["results"]
        ages = [next(v["age"] for v in TOY if v["doc_id"] == r["doc_id"]) for r in out["results"]]
        assert all(50 <= a <= 60 for a in ages), (msg, ages)  # nothing outside the range asked for


def test_follow_up_without_a_model_search_is_searched_by_rules():
    """Seen on a Colab GPU run: Qwen 7B answered "only women" without calling search_visits, so no results came back."""
    pytest.importorskip("langchain")
    from langchain_core.messages import AIMessage
    from tests.test_lc_agent import call, cite_from_last_tool
    agent, _ = _tool_agent([call("search_visits", query="insulin"), cite_from_last_tool(2),
                            lambda m: AIMessage(content="Here are the women.")])  # no search on the follow-up
    session = agent.new_session()
    agent.turn(session, "Which patients are on insulin?")
    out = agent.turn(session, "only women")
    sex = {v["doc_id"]: v["sex"] for v in TOY}
    assert out["results"] and all(sex[r["doc_id"]] == "F" for r in out["results"])
    assert out["searches"][0]["filters"] == {"sex": "F"} and "searched by rules" in out["fallback"]
    assert out["checks"]["citations"]  # the quoted answer cites the visits shown


def test_fuse_puts_visits_found_by_several_searches_first():
    lc = pytest.importorskip("core.lc_agent")
    assert lc.fuse([["V1", "V2", "V3"], ["V3", "V2"], ["V2"]])[:2] == ["V2", "V3"]
    assert lc.fuse([]) == []


def test_answer_without_citations_is_retried_once():
    pytest.importorskip("langchain")
    from langchain_core.messages import AIMessage
    from tests.test_lc_agent import call, cite_from_last_tool
    agent, model = _tool_agent([call("search_visits", query="insulin"),
                                lambda m: AIMessage(content="Several patients take insulin."),  # prose, no IDs
                                cite_from_last_tool(2)])  # the retry answers in the cited format
    out = agent.turn(agent.new_session(), "Which patients are on insulin?")
    assert out["retried_for_citations"] and out["fallback"] is None and out["checks"]["citations"]
    assert "Rewrite your answer" in [m for m in model.seen[-1] if m.type == "human"][-1].content


def test_several_searches_are_fused_for_the_results():
    pytest.importorskip("langchain")
    from tests.test_lc_agent import call, cite_from_last_tool
    agent, _ = _tool_agent([call("search_visits", query="insulin"), call("search_visits", query="glargine"),
                            cite_from_last_tool(2)])
    out = agent.turn(agent.new_session(), "Which patients are on insulin?")
    assert len(out["searches"]) == 2 and out["ranked_ids"] and out["results"]
    assert out["ranked_ids"][0] == "V1"  # found by both searches (insulin glargine) ranks first


MEMORY_TOY = TOY + [toy_visit(4, "Hypertension", "Blood pressure high. On lisinopril. No insulin.", "F", 70),
                    toy_visit(5, "Type 2 diabetes; hypertension", "Insulin glargine continued. Hypertension controlled on lisinopril.", "M", 58)]


def _rule_agent(visits=MEMORY_TOY):
    from core.agent import Agent
    return Agent(Searcher(visits, SYSTEMS["observer_sparse"]), {v["doc_id"]: v for v in visits}, llm="none")


def test_which_of_them_searches_only_the_previous_results():
    agent = _rule_agent()
    s = agent.new_session()
    first = agent.turn(s, "Which patients are on insulin?")
    earlier = set(s["result_ids"])
    assert first["results"] and "V4" not in earlier  # V4 has no insulin
    out = agent.turn(s, "which of them have hypertension?")
    assert out["action"] == "narrow" and out["results"]
    assert {r["doc_id"] for r in out["results"]} <= earlier  # never V4, although V4 has hypertension
    assert "among the" in out["reply"]
    women = agent.turn(s, "only women")  # a later refinement stays inside the narrowed set
    assert women["action"] == "refine" and all(r["doc_id"] in earlier for r in women["results"])
    fresh = agent.turn(s, "Which patients have hypertension?")  # a new question starts over
    assert fresh["action"] == "search" and "V4" in {r["doc_id"] for r in fresh["results"]}


def test_describe_and_visit_answer_from_the_conversation():
    agent = _rule_agent()
    s = agent.new_session()
    agent.turn(s, "Which patients are on insulin?")
    meds = agent.turn(s, "what medications are they on?")
    assert meds["action"] == "describe" and meds["reply"].startswith("Medications for the")
    assert {r["doc_id"] for r in meds["results"]} == set(s["shown_ids"])
    shown = s["shown_ids"][0]
    one = agent.turn(s, f"tell me more about {shown}")
    assert one["action"] == "visit" and f"[{shown}]" in one["reply"] and one["checks"]["citations"] == [shown]
    assert "hasn't been shown" in agent.turn(s, "tell me more about V4")["reply"]  # not shown in this conversation
    assert any(any(r["context"].values()) for r in meds["results"])  # mention labels for the current concept


def test_describe_after_a_search_that_found_nothing():
    agent = _rule_agent()
    s = agent.new_session()
    agent.turn(s, "Which patients are on insulin?")
    assert s["shown_ids"]
    empty = agent.turn(s, "only those over 110")
    assert not empty["results"] and s["shown_ids"] == []  # "they" no longer means the earlier visits
    assert agent.turn(s, "what medications are they on?")["reply"].startswith("There are no visits shown")


def test_tool_agent_keeps_the_conversation_too():
    pytest.importorskip("langchain")
    from tests.test_lc_agent import call, cite_from_last_tool
    agent, model = _tool_agent([call("search_visits", query="insulin"), cite_from_last_tool(3),
                                call("search_visits", query="hypertension"), cite_from_last_tool(3)], MEMORY_TOY)
    s = agent.new_session()
    agent.turn(s, "Which patients are on insulin?")
    earlier = set(s["result_ids"])
    out = agent.turn(s, "which of them have hypertension?")
    assert out["results"] and {r["doc_id"] for r in out["results"]} <= earlier and "V4" not in earlier
    assert "limited to those visits" in [m for m in model.seen[-1] if m.type == "human"][-1].content
    meds = agent.turn(s, "what medications are they on?")  # answered from the conversation, no model call
    assert meds["action"] == "describe" and meds["results"]


def test_between_x_to_y_and_new_ages_replace_old_ones():
    """Seen in the page: "between 60 to 65 and are female" after "those over 60" kept age >= 61 and showed ages 67-74."""
    from core.agent import _empty_filters, parse_filters, rule_plan
    assert parse_filters("show patients that are between 60 to 65 and are female") == {"sex": "F", "age_min": 60, "age_max": 65}
    assert parse_filters("from 60 to 65") == {"age_min": 60, "age_max": 65}
    assert parse_filters("from 2 to 3 visits") == {}
    state = {"query": "HTN", "filters": {**_empty_filters(), "sex": "F", "age_min": 61}}
    plan = rule_plan("show patients that are between 60 to 65 and are female", state)
    assert plan["action"] == "refine" and (plan["filters"]["age_min"], plan["filters"]["age_max"]) == (60, 65)
    later = rule_plan("over 60", {"query": "HTN", "filters": {**_empty_filters(), "age_max": 49}})
    assert (later["filters"]["age_min"], later["filters"]["age_max"]) == (61, None)  # replaces "under 50"
    agent = _rule_agent()
    s = agent.new_session()
    agent.turn(s, "Which patients are on insulin?")
    agent.turn(s, "those over 60")
    out = agent.turn(s, "show patients that are between 55 to 65")
    ages = {v["doc_id"]: v["age"] for v in MEMORY_TOY}
    assert out["results"] and all(55 <= ages[r["doc_id"]] <= 65 for r in out["results"])


def test_refinement_searches_the_earlier_concept_whatever_the_model_types():
    """Colab run: for "those over 60" Qwen searched "over 60" and found nothing."""
    pytest.importorskip("langchain")
    from tests.test_lc_agent import call, cite_from_last_tool
    agent, _ = _tool_agent([call("search_visits", query="insulin"), cite_from_last_tool(2),
                            call("search_visits", query="over 60"), cite_from_last_tool(2)], MEMORY_TOY)
    s = agent.new_session()
    agent.turn(s, "Which patients are on insulin?")
    out = agent.turn(s, "those over 60")
    assert out["searches"][0]["query"] == "insulin" and out["results"]


def test_no_visit_mentions_the_concept_means_abstain_with_a_warning(monkeypatch):
    """Colab run: for "leprosy" Qwen listed weak matches as if they answered the question."""
    pytest.importorskip("langchain")
    from core import clinical
    from tests.test_lc_agent import call, cite_from_last_tool
    zero = {"affirmed": 0, "negated": 0, "family": 0, "historical": 0}
    monkeypatch.setattr(clinical, "classify_mentions", lambda v, q: dict(zero))
    agent, _ = _tool_agent([call("search_visits", query="insulin"), cite_from_last_tool(2)])
    out = agent.turn(agent.new_session(), "Which patients have leprosy?")
    assert out["checks"]["abstained"] and any("weak matches" in n for n in out["notes"])


def test_embeddings_are_cached_beside_the_data(monkeypatch, tmp_path):
    import numpy as np
    from core import data, retrieval
    monkeypatch.setattr(data, "TABLES", tmp_path)
    monkeypatch.setattr(retrieval, "_CHUNK_VECS", {})
    monkeypatch.delenv("OBSERVER_EMBED_CACHE", raising=False)  # this test checks the default folder beside the data
    (tmp_path / "note.csv").write_text("id\n", encoding="utf-8")
    calls = []

    class Model:
        def encode(self, texts, normalize_embeddings=True, batch_size=16):
            calls.append(len(texts))
            return np.ones((len(texts), 4))
    first = retrieval._cached_encode(Model(), "Qwen/Qwen3-Embedding-0.6B", ["a", "b"])
    again = retrieval._cached_encode(Model(), "Qwen/Qwen3-Embedding-0.6B", ["a", "b"])
    assert calls == [2, 1] and np.allclose(first, again)  # the second start-up checks one chunk, then reads the file
    assert list((tmp_path / ".embeddings").glob("*.npy"))
    retrieval._cached_encode(Model(), "Qwen/Qwen3-Embedding-0.6B", ["a", "c"])
    assert calls == [2, 1, 1]  # different texts: only the new chunk is embedded

    class Other(Model):
        def encode(self, texts, normalize_embeddings=True, batch_size=16):
            calls.append(len(texts))
            return np.zeros((len(texts), 4))
    assert not retrieval._cached_encode(Other(), "Qwen/Qwen3-Embedding-0.6B", ["a", "b"]).any()  # a changed model: re-embedded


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


def test_service_builds_once_under_concurrent_requests(monkeypatch):
    """Requests that arrive while the index is still being built wait for that build instead of starting their own."""
    import threading
    from app import service
    built = []

    def slow_build(source):
        built.append(source)
        import time
        time.sleep(0.2)
        service.STATE["searchers"][source] = object()
        return service.STATE["searchers"][source]

    monkeypatch.setattr(service, "_build_searcher", lambda source: slow_build(source) if source not in
                        service.STATE["searchers"] else service.STATE["searchers"][source])
    monkeypatch.setitem(service.STATE, "searchers", {})
    threads = [threading.Thread(target=service.searcher) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert built == ["real"]


def test_embedding_cache_folder_can_be_set(monkeypatch, tmp_path):
    import numpy as np
    from core import data, retrieval
    monkeypatch.setattr(data, "TABLES", tmp_path / "Tables")
    (tmp_path / "Tables").mkdir()
    (tmp_path / "Tables" / "note.csv").write_text("id\n", encoding="utf-8")
    monkeypatch.setenv("OBSERVER_EMBED_CACHE", str(tmp_path / "cache"))

    class Model:
        def encode(self, texts, **kw):
            return np.ones((len(texts), 3))
    retrieval._cached_encode(Model(), "some/model", ["a", "b"])
    assert len(list((tmp_path / "cache").glob("*.npy"))) == 1


def test_a_corpus_with_one_new_visit_embeds_only_that_visit(monkeypatch, tmp_path):
    import numpy as np
    from core import data, retrieval
    monkeypatch.setattr(data, "TABLES", tmp_path)
    monkeypatch.setattr(retrieval, "_CHUNK_VECS", {})
    seen = []

    class Model:
        def encode(self, texts, **kw):
            seen.append(list(texts))
            return np.ones((len(texts), 3))
    retrieval._cached_encode(Model(), "m", ["a", "b", "c"])
    out = retrieval._cached_encode(Model(), "m", ["a", "b", "c", "planted"])
    assert seen == [["a", "b", "c"], ["planted"]] and out.shape == (4, 3)


@pytest.mark.parametrize("question,intent", [
    ("family history of diabetes", {"family"}),
    ("patients with a family history of heart disease", {"family"}),
    ("history of stroke", {"historical"}),
    ("patients who denied chest pain", {"negated"}),
])
def test_family_history_questions_are_not_past_history_questions(question, intent):
    from core import clinical
    assert clinical.query_intent(question) & {"negated", "family", "historical"} == intent


def test_family_history_question_skips_the_patients_own_history():
    from core.retrieval import SYSTEMS, Searcher
    needs_ranker_packages()
    visits = [toy_visit(1, "Diabetes", "History of diabetes. On metformin."),
              toy_visit(2, "Hypertension", "Mother with diabetes. BP controlled."),
              toy_visit(3, "Diabetes", "Diabetes, A1c 8. Father with diabetes.")]
    ids = [r["doc_id"] for r in Searcher(visits, SYSTEMS["observer_ltr"]).search("family history of diabetes", k=3)]
    assert "V1" not in ids and "V2" in ids
