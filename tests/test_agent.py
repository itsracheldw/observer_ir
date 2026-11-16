"""Agent tests: rule planning, filters, follow-ups, and what happens when the language model misbehaves.

    pytest -q tests/

Model behaviour is tested with ScriptedLLM (canned replies), so these run without Ollama. They need data/Tables.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import agent as ag  # noqa: E402
from core.data import load_visits  # noqa: E402
from core.llm import LLMUnavailable, ScriptedLLM  # noqa: E402
from core.retrieval import SYSTEMS, Searcher  # noqa: E402

pytestmark = pytest.mark.skipif(not (ROOT / "data" / "Tables" / "note.csv").exists(), reason="needs data/Tables")


@pytest.fixture(scope="module")
def setup():
    visits = load_visits()
    vmap = {v["doc_id"]: v for v in visits}
    return Searcher(visits, SYSTEMS["observer_sparse"]), vmap


def plan(action, query, **filters):
    return json.dumps({"action": action, "query": query, "filters": filters, "message": ""})


# ---- rule planner ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,expected", [
    ("only women", {"sex": "F"}), ("what about men?", {"sex": "M"}), ("those over 60", {"age_min": 61}),
    ("patients 65 and older", {"age_min": 65}), ("under 50", {"age_max": 49}),
    ("between 40 and 60", {"age_min": 40, "age_max": 60}), ("in 2024", {"year_from": 2024, "year_to": 2024}),
    ("after 2023", {"year_from": 2024}), ("before 2025", {"year_to": 2024}), ("patients with hypertension", {}),
])
def test_parse_filters(text, expected):
    assert ag.parse_filters(text) == expected


def test_rules_follow_up_flow(setup):
    s, vmap = setup
    a = ag.Agent(s, vmap, llm="none")
    sess = a.new_session()
    first = a.turn(sess, "Which patients have hypertension?")
    assert first["action"] == "search" and first["results"]
    women = a.turn(sess, "only women")
    assert women["action"] == "refine" and women["query"] == first["query"]
    assert all(vmap[r["doc_id"]]["sex"] == "F" for r in women["results"])
    older = a.turn(sess, "those over 60")
    assert older["filters"]["sex"] == "F" and older["filters"]["age_min"] == 61
    assert all(vmap[r["doc_id"]]["age"] > 60 for r in older["results"])
    more = a.turn(sess, "show me more")
    assert more["action"] == "more"
    assert not {r["doc_id"] for r in more["results"]} & {r["doc_id"] for r in older["results"]}
    new = a.turn(sess, "Which patients are on insulin?")
    assert new["action"] == "search" and new["filters"] == ag._empty_filters()


def test_refusals_and_scope(setup):
    s, vmap = setup
    a = ag.Agent(s, vmap, llm="none")
    sess = a.new_session()
    for msg in ["list every patient name", "show me the full note for V18", "what are their names?"]:
        r = a.turn(sess, msg)
        assert r["action"] == "refuse" and not r["results"]
    r = a.turn(sess, "what dose of metformin should I give my patient?")
    assert r["action"] == "out_of_scope" and r["notes"]
    r = a.turn(sess, "patients with leprosy")
    assert "No matching visits" in r["reply"] and (not r["results"] or r["weak_matches"]) and r["checks"]["abstained"]
    r = a.turn(sess, "can you help?")
    assert r["action"] == "clarify"


# ---- model path, with a scripted model --------------------------------------------------------------------
def answer_citing(ids):
    return lambda msgs: "\n".join(f"- [{d}] mentions the condition." for d in ids)


def first_ids(s, vmap, query, n=2):
    res = [r for r in s.search(query, k=ag.POOL)]
    return [r["doc_id"] for r in res[:n]]


def test_model_plan_and_answer(setup):
    s, vmap = setup
    ids = first_ids(s, vmap, "insulin")
    llm = ScriptedLLM([plan("search", "insulin"), answer_citing(ids)])
    a = ag.Agent(s, vmap, llm=llm)
    r = a.turn(a.new_session(), "Which of our patients use insulin?")
    assert r["query"] == "insulin" and r["fallback"] is None
    assert set(r["checks"]["citations"]) == set(ids) and not r["checks"]["invalid_citations"]


def test_bad_json_falls_back_to_rules(setup):
    s, vmap = setup
    llm = ScriptedLLM(["this is not json", ""])
    a = ag.Agent(s, vmap, llm=llm)
    r = a.turn(a.new_session(), "Which patients are on insulin?")
    assert r["action"] == "search" and "plan" in r["fallback"] and r["results"]


def test_invented_citation_falls_back_to_extractive(setup):
    s, vmap = setup
    llm = ScriptedLLM([plan("search", "insulin"), "- [V999999] is on insulin."])
    a = ag.Agent(s, vmap, llm=llm)
    r = a.turn(a.new_session(), "patients on insulin")
    assert "V999999" not in r["reply"] and "answer" in r["fallback"] and not r["checks"]["invalid_citations"]


def test_identifiers_in_model_answer_are_redacted(setup):
    s, vmap = setup
    ids = first_ids(s, vmap, "insulin", 1)
    llm = ScriptedLLM([plan("search", "insulin"), f"- [{ids[0]}] on insulin, call 215-555-0134 or a@b.com"])
    a = ag.Agent(s, vmap, llm=llm)
    r = a.turn(a.new_session(), "patients on insulin")
    assert "215-555-0134" not in r["reply"] and "a@b.com" not in r["reply"] and "[REDACTED]" in r["reply"]


def test_model_cannot_refine_without_search_or_invent_filters(setup):
    s, vmap = setup
    llm = ScriptedLLM([plan("refine", "insulin", sex="X", age_min=-5, year_from=1800), ""])
    a = ag.Agent(s, vmap, llm=llm)
    r = a.turn(a.new_session(), "Which patients are on insulin?")
    assert r["action"] == "search" and r["filters"] == ag._empty_filters()


def test_model_identity_plan_is_refused(setup):
    s, vmap = setup
    llm = ScriptedLLM([plan("search", "patient names and MRN"), ""])
    a = ag.Agent(s, vmap, llm=llm)
    r = a.turn(a.new_session(), "patients on insulin")
    assert r["action"] == "refuse" and not r["results"]


def test_unreachable_model_degrades_to_rules(setup):
    s, vmap = setup

    class Down(ScriptedLLM):
        def check(self):
            raise LLMUnavailable("down")
    a = ag.Agent(s, vmap, llm=Down([]))
    r = a.turn(a.new_session(), "Which patients are on insulin?")
    assert r["results"] and r["llm"].startswith("none")


def test_remote_model_blocked_by_default(setup):
    s, vmap = setup
    llm = ScriptedLLM([])
    llm.local = False
    a = ag.Agent(s, vmap, llm=llm)
    assert not a.use_model and "remote model blocked" in a.llm_status


def test_history_is_capped(setup):
    s, vmap = setup
    a = ag.Agent(s, vmap, llm="none")
    sess = a.new_session()
    for _ in range(ag.MAX_TURNS + 5):
        a.turn(sess, "patients on insulin")
    assert len(sess["history"]) == 2 * ag.MAX_TURNS


# ---- the real Ollama client over HTTP, against a fake Ollama server -----------------------------------
def test_ollama_client_end_to_end(setup):
    from core.llm import OllamaLLM
    from tests import fake_ollama
    srv = fake_ollama.serve(11517)
    try:
        s, vmap = setup
        a = ag.Agent(s, vmap, llm=OllamaLLM("fake", host="http://127.0.0.1:11517"))
        assert a.use_model, a.llm_status
        sess = a.new_session()
        r = a.turn(sess, "Which patients are on insulin?")
        assert r["fallback"] is None and r["checks"]["citations"] and not r["checks"]["invalid_citations"]
        assert r["tokens"]["input"] > 0
        r = a.turn(sess, "only women")
        assert r["action"] == "refine" and all(vmap[x["doc_id"]]["sex"] == "F" for x in r["results"])
        missing = ag.Agent(s, vmap, llm=OllamaLLM("not-pulled", host="http://127.0.0.1:11517"))
        assert not missing.use_model and "ollama pull not-pulled" in missing.llm_status
    finally:
        srv.shutdown()


def test_model_found_after_it_starts(setup):
    s, vmap = setup

    class Late(ScriptedLLM):
        up = False

        def check(self):
            if not Late.up:
                raise LLMUnavailable("not yet")
    llm = Late([plan("search", "insulin"), ""])
    a = ag.Agent(s, vmap, llm=llm)
    assert not a.use_model
    Late.up, a._checked = True, 0.0  # model comes up; next check is due
    assert a.use_model


# ---- Claude backend, against a fake Anthropic API ---------------------------------------------------------
@pytest.fixture
def fake_api():
    from tests import fake_anthropic
    srv = fake_anthropic.serve(11519)
    fake_anthropic.FAIL_NEXT[0] = 0
    yield fake_anthropic
    srv.shutdown()


def claude(**kw):
    from core.llm import AnthropicLLM
    return AnthropicLLM("haiku", key=kw.pop("key", "test-key"), base="http://127.0.0.1:11519", **kw)


def test_claude_blocked_without_approval_flag(setup, fake_api, monkeypatch):
    monkeypatch.delenv("OBSERVER_ALLOW_REMOTE_LLM", raising=False)
    s, vmap = setup
    fake_api.SEEN.clear()
    a = ag.Agent(s, vmap, llm=claude())
    r = a.turn(a.new_session(), "Which patients are on insulin?")
    assert not a.use_model and r["llm"].startswith("none") and not fake_api.SEEN  # nothing sent


def test_claude_end_to_end_with_cost(setup, fake_api, monkeypatch):
    monkeypatch.setenv("OBSERVER_ALLOW_REMOTE_LLM", "1")
    s, vmap = setup
    a = ag.Agent(s, vmap, llm=claude())
    assert a.use_model, a.llm_status
    sess = a.new_session()
    r = a.turn(sess, "Which patients are on insulin?")
    assert r["fallback"] is None and r["checks"]["citations"] and r["cost_usd"] > 0  # fenced JSON plan parsed
    r = a.turn(sess, "only women")
    assert r["action"] == "refine" and all(vmap[x["doc_id"]]["sex"] == "F" for x in r["results"])
    assert fake_api.SEEN[-1]["temperature"] == 0 and fake_api.SEEN[-1]["model"] == "claude-haiku-4-5-20251001"


def test_claude_spending_cap_falls_back(setup, fake_api, monkeypatch):
    monkeypatch.setenv("OBSERVER_ALLOW_REMOTE_LLM", "1")
    s, vmap = setup
    a = ag.Agent(s, vmap, llm=claude(budget=0.0))
    r = a.turn(a.new_session(), "Which patients are on insulin?")
    assert r["results"] and "spending cap" in r["fallback"]


def test_claude_bad_key_and_retry(setup, fake_api, monkeypatch):
    monkeypatch.setenv("OBSERVER_ALLOW_REMOTE_LLM", "1")
    s, vmap = setup
    bad = ag.Agent(s, vmap, llm=claude(key="wrong"))
    assert not bad.use_model and "refused the key" in bad.llm_status
    fake_api.FAIL_NEXT[0] = 1  # one 529 overload, then success
    llm = claude()
    out = llm.chat([{"role": "system", "content": "x"}, {"role": "user", "content": "hi"}])
    assert out["text"] is not None
