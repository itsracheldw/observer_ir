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


@pytest.mark.parametrize("question,plan", [
    ("Compare patients on a GLP-1 drug with diabetic patients who are not", ("compare_rest", "GLP-1 drug", "diabetes")),
    ("Among patients with hypertension, which are not on any blood pressure medication?",
     ("exclude", "hypertension", "blood pressure medication")),
    ("Why were statins changed or stopped across visits?", ("evidence", "statin", None)),
    ("What other conditions are most common among patients with depression?", ("profile", "depression", None)),
    ("Compare women and men with hypertension", ("sexes", "hypertension", None)),
    ("Profile the patients who denied chest pain", ("profile", "denied chest pain", None)),
    ("Compare patients with diabetes and patients with hypertension", ("compare", "diabetes", "hypertension")),
])
def test_research_questions_become_plans(question, plan):
    from core import research
    p = research.parse_plan(question)
    assert (p["kind"], p["a"], p["b"]) == plan


def test_drug_class_groups_use_medication_orders():
    from core import research
    from core.agent import _empty_filters, passes
    assert research.class_group(VMAP, "statin", _empty_filters(), passes) == ["V1"]
    bp = research.class_group(VMAP, "blood pressure medication", _empty_filters(), passes)
    assert bp == ["V2", "V3"]


def test_research_turn_runs_the_plan_and_keeps_a_checked_summary():
    from tests.test_lc_agent import say
    agent, model = _agent([say("Among diabetic visits [S1], 2 are on metformin [S2] and 1 is not [S3], e.g. [V2].")])
    out = agent.turn(agent.new_session(), "Compare diabetic patients on metformin with diabetic patients who are not")
    assert out["action"] == "research" and out["fallback"] is None
    assert out["plan"]["kind"] == "compare_rest" and out["analysis"][0]["kind"] == "compare"
    assert "[S3]" in out["reply"] and out["groups"]["S3"]["size"] == 1
    assert len(model.seen) == 1  # one model call: the summary; the plan came from rules


def test_summary_with_a_number_not_in_the_results_is_replaced():
    from tests.test_lc_agent import say
    agent, _ = _agent([say("Most patients with diabetes [S1] are women (87%).")])
    out = agent.turn(agent.new_session(), "Profile patients with type 2 diabetes")
    assert "numbers not in the results" in out["fallback"] and "87%" not in out["reply"]
    assert out["reply"].startswith("[S1]") and out["analysis"][0]["kind"] == "profile"


def test_evidence_turn_collects_reasons():
    from tests.test_lc_agent import say
    agent, _ = _agent([say("Metformin was stopped for diarrhea in [V1] [S1].")])
    out = agent.turn(agent.new_session(), "Why was metformin stopped across visits?")
    ev = next(a for a in out["analysis"] if a["kind"] == "evidence")
    assert ev["items"][0]["id"] == "V1" and "diarrhea" in ev["items"][0]["passages"][0].lower()
    assert out["fallback"] is None


def test_unrecognised_research_question_falls_back_to_search():
    from tests.test_lc_agent import call, cite_from_last_tool, say
    agent, _ = _agent([say("not json"), call("search_visits", query="knee pain"), cite_from_last_tool(1)])
    out = agent.turn(agent.new_session(), "What patterns do you see across visits?")
    assert out["action"] == "agent"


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


def test_drug_class_needs_an_order_or_an_affirmed_mention():
    from core import research
    statins = research.DRUG_CLASSES["statin"]
    assert research.affirmed_mention("Plan: start atorvastatin 20 mg nightly.", statins)
    assert not research.affirmed_mention("Statin: not indicated at this time.", statins)
    assert not research.affirmed_mention("Patient is not on a statin.", statins)
    assert not research.affirmed_mention("Mother takes simvastatin.", statins)
    assert not research.affirmed_mention("Doctor: Are you taking your statin?", statins)


def test_evidence_passage_is_centred_on_the_drug():
    from core import research
    v = {"V9": {"doc_id": "V9", "visit_date": "2024-01-01",
                "text": "Assessment and plan. " + "Unrelated words here " * 30 + "atorvastatin stopped due to myalgia, "
                        "switched to rosuvastatin 5 mg."}}
    ev = research.evidence(v, ["V9"], "statin", "why stopped")
    assert "atorvastatin stopped due to myalgia" in ev[0]["passages"][0] and len(ev[0]["passages"][0]) < 260


def test_exclusion_question_takes_the_research_path_without_cue_words():
    from tests.test_lc_agent import say
    agent, _ = _agent([say("[S3] 1 of the 2 visits with hypertension have no blood pressure medication.")])
    out = agent.turn(agent.new_session(), "Among patients with hypertension, which are not on any blood pressure medication?")
    assert out["action"] == "research" and out["plan"]["kind"] == "exclude"
