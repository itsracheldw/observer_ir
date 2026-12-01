"""Research mode: cohort analytics (core/analysis.py), the cohort tools and a scripted research turn. Toy visits only."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import analysis  # noqa: E402


def v(n, dx, meds, sex, age, text, code=""):
    return {"doc_id": f"V{n}", "patient_id": f"P{n}", "source": "real", "visit_date": f"202{n % 3 + 2}-02-01",
            "diagnosis": dx, "icd_code": code, "conditions": [[dx, code]], "medications": meds, "text": text,
            "sex": sex, "race": "unknown", "age": age, "has_transcript": n % 2 == 0}


VISITS = [
    v(1, "Type 2 diabetes", "METFORMIN HCL 500 MG TABLET; ATORVASTATIN 40 MG TABLET", "F", 64,
      "Type 2 diabetes. Metformin stopped because of diarrhea. Continue atorvastatin.", "E11.9"),
    v(2, "Type 2 diabetes", "INSULIN GLARGINE 100 UNIT/ML; LISINOPRIL 10 MG TABLET", "M", 58,
      "Type 2 diabetes on insulin. Hypertension on lisinopril.", "E11.9"),
    v(3, "Hypertension", "LISINOPRIL 10 MG TABLET", "F", 71, "Hypertension. Blood pressure high. Continue lisinopril.", "I10"),
    v(4, "Type 2 diabetes", "METFORMIN HCL 1000 MG TABLET", "M", 49, "Type 2 diabetes. Metformin continued.", "E11.9"),
    v(5, "Knee pain", "", "F", 35, "Knee pain after a fall. No diabetes.", "M25.561"),
]
VMAP = {x["doc_id"]: x for x in VISITS}


def test_drug_names_drop_dose_and_form():
    assert analysis.drug_name("ATORVASTATIN 40 MG TABLET") == "atorvastatin"
    assert analysis.drug_name("METFORMIN HCL 500 MG TABLET") == "metformin"
    assert analysis.drug_name("INSULIN GLARGINE 100 UNIT/ML") == "insulin glargine"


def test_profile_counts_structured_fields_only():
    p = analysis.profile(VMAP, ["V1", "V2", "V4"])
    assert p["visits"] == 3 and p["patients"] == 3 and p["sex"] == {"F": 1, "M": 2}
    assert p["age"]["median"] == 58 and p["age"]["bands"]["55-64"] == 2 and p["age"]["bands"]["40-54"] == 1
    assert p["top_diagnoses"][0] == {"name": "Type 2 diabetes (E11.9)", "count": 3, "share": 1.0}
    assert {m["name"]: m["count"] for m in p["top_medications"]}["metformin"] == 2
    assert "population" in p["caveat"]
    assert analysis.profile(VMAP, [])["visits"] == 0


def test_compare_and_combine():
    c = analysis.compare(VMAP, ["V1", "V4"], ["V2", "V3"])
    meds = {d["name"]: d for d in c["differences"]["top_medications"]}
    assert meds["metformin"]["a"] == 1.0 and meds["metformin"]["b"] == 0.0 and c["overlap"] == 0
    assert analysis.combine(["V1", "V2", "V4"], ["V2"], "minus") == ["V1", "V4"]
    assert analysis.combine(["V1", "V2"], ["V2", "V3"], "and") == ["V2"]
    assert analysis.combine(["V1"], ["V3", "V1"], "or") == ["V1", "V3"]
    with pytest.raises(ValueError):
        analysis.combine(["V1"], ["V2"], "xor")


def _agent(script):
    pytest.importorskip("langchain")
    from core import lc_agent as lc
    from core.retrieval import SYSTEMS, Searcher
    from tests.test_lc_agent import FakeToolModel
    model = FakeToolModel(script=script, seen=[])
    return lc.ToolAgent(Searcher(VISITS, SYSTEMS["observer_sparse"]), VMAP, "test", chat_model=model), model


def test_research_turn_builds_groups_and_reports_tool_numbers():
    from tests.test_lc_agent import call, say
    agent, model = _agent([call("find_cohort", query="type 2 diabetes"), call("find_cohort", query="metformin"),
                           call("combine_cohorts", first="S1", second="S2", operation="minus"),
                           call("compare_cohorts", first="S2", second="S3"),
                           say("Among diabetic visits, those without metformin [S3] are more often on insulin than "
                               "those on metformin [S2], e.g. [V2].")])
    s = agent.new_session()
    out = agent.turn(s, "Compare diabetic patients on metformin with those without metformin")
    assert out["fallback"] is None and "[S3]" in out["reply"]
    assert set(out["groups"]) == {"S1", "S2", "S3"} and out["groups"]["S3"]["size"] == 1
    assert out["analysis"][0]["kind"] == "compare" and out["analysis"][0]["comparison"]["a"]["visits"] == 2
    assert sorted(out["ranked_ids"]) == ["V1", "V4"]  # the focus group (S2), whole, for export / save as cohort
    assert any("population" in n for n in out["notes"])
    assert "Research questions" in model.seen[0][0].content  # the research prompt is in the system message


def test_answer_citing_an_unknown_group_falls_back_to_the_tool_numbers():
    from tests.test_lc_agent import call, say
    agent, _ = _agent([call("find_cohort", query="type 2 diabetes"), call("profile_cohort", cohort="S1"),
                       say("Most are women [S9].")])
    out = agent.turn(agent.new_session(), "Profile the patients with type 2 diabetes")
    assert "S9" in out["fallback"] and out["reply"].startswith("[S1]") and "3 visits" in out["reply"]


def test_model_cannot_add_filters_the_researcher_did_not_state():
    from tests.test_lc_agent import call, say
    agent, _ = _agent([call("find_cohort", query="type 2 diabetes", sex="F", age_min=60), say("[S1] found.")])
    out = agent.turn(agent.new_session(), "What do patients with type 2 diabetes have in common?")
    assert out["groups"]["S1"]["size"] == 3  # sex and age ignored: the question named neither
    agent, _ = _agent([call("find_cohort", query="type 2 diabetes", sex="F"), say("[S1] found.")])
    out = agent.turn(agent.new_session(), "Profile women with type 2 diabetes")
    assert out["groups"]["S1"]["size"] == 1


def test_evidence_tool_returns_redacted_passages_per_visit():
    from tests.test_lc_agent import call, say
    agent, model = _agent([call("find_cohort", query="metformin"),
                           call("cohort_evidence", cohort="S1", question="why was metformin stopped"),
                           say("Metformin was stopped for diarrhea in [V1] [S1].")])
    out = agent.turn(agent.new_session(), "Why was metformin stopped across visits?")
    tool_text = [m.content for m in model.seen[-1] if m.type == "tool"][-1]
    assert "[V1]" in tool_text and "diarrhea" in tool_text and out["fallback"] is None


def test_cross_encoder_blend_reorders_the_top_only(monkeypatch):
    from core import retrieval
    results = [{"doc_id": f"V{i}", "score": s, "chunk": "x"} for i, s in enumerate([0.9, 0.8, 0.7, 0.6], 1)]
    monkeypatch.setattr(retrieval, "cross_encode", lambda q, rows, key: [0.0, 1.0, 0.0][:len(rows)])
    out = retrieval.blend_cross_encoder("q", [dict(r) for r in results], "medcpt", 0.5, 3)
    assert [r["doc_id"] for r in out] == ["V2", "V1", "V3", "V4"]  # V2: 0.5*0.8 + 0.5*1 = 0.9 > V1 0.45
    assert out[-1]["score"] == pytest.approx(0.3) and out[0]["ce"] == 1.0
    same = retrieval.blend_cross_encoder("q", [dict(r) for r in results], "medcpt", 0.0, 3)
    assert [r["doc_id"] for r in same] == ["V1", "V2", "V3", "V4"]  # weight 0 = the learned re-ranker alone
    assert "medcpt" in retrieval.CROSS_ENCODERS and retrieval.SYSTEMS["observer_ltr_ce"]["cross_encoder"] == "medcpt"
