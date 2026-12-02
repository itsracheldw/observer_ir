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


def plan(**kw):
    import json
    from tests.test_lc_agent import say
    return say(json.dumps(kw))


METFORMIN_PLAN = dict(intent="compare", groups=[
    {"name": "A", "concept": "diabetic patients on metformin", "terms": ["metformin", "Glucophage"]},
    {"name": "B", "concept": "type 2 diabetes", "terms": ["type 2 diabetes", "E11"]}],
    ops=[{"result": "C", "op": "minus", "left": "B", "right": "A"}], compare=["A", "C"], target="A")


def test_model_plan_runs_and_a_checked_summary_is_kept():
    from tests.test_lc_agent import say
    agent, model = _agent([plan(**METFORMIN_PLAN),
                           say("Of the diabetic visits, those on metformin [S1] differ from the rest [S3], e.g. [V2].")])
    out = agent.turn(agent.new_session(), "Compare diabetic patients on metformin with diabetic patients who are not")
    assert out["action"] == "research" and out["fallback"] is None and out["plan"]["planned_by"] == "model"
    assert out["analysis"][0]["kind"] == "compare" and "[S3]" in out["reply"]
    assert out["groups"]["S1"]["size"] == 2 and out["groups"]["S3"]["size"] == 1
    assert len(model.seen) == 2  # the plan, then the summary


def test_model_terms_expand_the_concept():
    from tests.test_lc_agent import say
    # "sugar pills" means nothing to the search; the model's terms (a brand name in the orders) find the visits
    agent, _ = _agent([plan(intent="list", groups=[{"name": "A", "concept": "sugar pills", "terms": ["Glucophage", "metformin"]}]),
                       say("[S1] 2 visits.")])
    out = agent.turn(agent.new_session(), "Which patients take sugar pills?")
    assert out["groups"]["S1"]["size"] == 2


def test_summary_with_a_number_not_in_the_results_is_replaced():
    from tests.test_lc_agent import say
    agent, _ = _agent([plan(intent="profile", groups=[{"name": "A", "concept": "type 2 diabetes", "terms": ["E11"]}]),
                       say("Most patients with diabetes [S1] are women (87%).")])
    out = agent.turn(agent.new_session(), "Profile patients with type 2 diabetes")
    assert "numbers not in the results" in out["fallback"] and "87%" not in out["reply"]
    assert out["analysis"][0]["kind"] == "profile"


def test_unusable_model_plan_falls_back_to_the_rule_parser():
    from tests.test_lc_agent import say
    agent, _ = _agent([say("not json"), say("still not json"), say("[S3] visits with hypertension.")])
    out = agent.turn(agent.new_session(), "Among patients with hypertension, which are not on any blood pressure medication?")
    assert out["action"] == "research" and out["plan"]["planned_by"].startswith("rules")


def test_invented_filters_are_dropped_and_stated_ones_kept():
    from core import research
    raw = {"intent": "profile", "groups": [{"name": "A", "concept": "diabetes", "sex": "F", "age_min": 60, "year_from": 2020}]}
    p = research.validate_plan(raw, "Profile patients with diabetes")
    assert p["groups"][0]["sex"] is None and p["groups"][0]["filters"] == {}
    p = research.validate_plan(raw, "Profile women over 60 with diabetes")
    assert p["groups"][0]["sex"] == "F" and p["groups"][0]["filters"] == {"age_min": 60}
    assert research.validate_plan({"intent": "explode"}, "x") is None
    assert research.validate_plan({"intent": "compare", "groups": [{"name": "A", "concept": "x"}]}, "x") is None


def test_evidence_turn_collects_reasons():
    from tests.test_lc_agent import say
    agent, _ = _agent([plan(intent="evidence", groups=[{"name": "A", "concept": "metformin", "terms": ["metformin"]}],
                            question="why metformin was stopped"),
                       say("Metformin was stopped for diarrhea in [V1] [S1].")])
    out = agent.turn(agent.new_session(), "Why was metformin stopped across visits?")
    ev = next(a for a in out["analysis"] if a["kind"] == "evidence")
    assert ev["items"][0]["id"] == "V1" and "diarrhea" in ev["items"][0]["passages"][0].lower()
    assert out["fallback"] is None


def test_catalog_lists_every_coded_diagnosis():
    from core import analysis
    c = analysis.catalog(VMAP)
    names = {d["name"]: d for d in c["diagnoses"]}
    assert names["Type 2 diabetes"]["visits"] == 3 and names["Type 2 diabetes"]["code"] == "E11.9"
    assert c["visits"] == 5 and c["patients"] == 5 and c["multi_visit_patients"] == 0


def test_catalog_question_needs_no_group():
    from tests.test_lc_agent import say
    agent, _ = _agent([plan(intent="catalog", groups=[]), say("The dataset has 5 visits.")])
    out = agent.turn(agent.new_session(), "What conditions are in the dataset?")
    assert out["analysis"][0]["kind"] == "catalog" and out["results"] == []


def test_simple_questions_still_use_the_search_agent():
    from tests.test_lc_agent import call, cite_from_last_tool
    agent, _ = _agent([plan(intent="search", groups=[]), call("search_visits", query="knee pain"), cite_from_last_tool(1)])
    out = agent.turn(agent.new_session(), "Which patients have knee pain?")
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




def test_catalog_endpoint(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from app import service
    monkeypatch.setitem(service.STATE, "visits", VMAP)
    c = TestClient(service.app, base_url="http://127.0.0.1").get("/catalog").json()
    assert c["visits"] == 5 and {d["name"] for d in c["diagnoses"]} >= {"Type 2 diabetes", "Hypertension"}
    assert "text" not in str(c.keys())


def test_follow_up_about_these_patients_stays_in_the_previous_group():
    from tests.test_lc_agent import say
    agent, _ = _agent([plan(intent="list", groups=[{"name": "A", "concept": "type 2 diabetes", "terms": ["E11"]}]),
                       say("[S1] 3 visits."),
                       # the model forgets the earlier question and plans a fresh group; the back-reference keeps it
                       plan(intent="profile", groups=[{"name": "A", "concept": "statin", "terms": ["atorvastatin"]}]),
                       say("[S2] visits.")])
    s = agent.new_session()
    agent.turn(s, "Which patients have type 2 diabetes?")
    out = agent.turn(s, "what other drugs are these patients using")
    assert out["plan"]["previous"] is True and out["groups"]["S3"]["size"] == 1  # statin within the 3 diabetic visits
    assert set(out["ranked_ids"]) <= {"V1", "V2", "V4"}


def test_profile_of_the_previous_group_needs_no_new_group():
    from tests.test_lc_agent import say
    agent, _ = _agent([plan(intent="list", groups=[{"name": "A", "concept": "type 2 diabetes", "terms": ["E11"]}]),
                       say("[S1] 3 visits."),
                       plan(intent="profile", groups=[], previous=True, target="P"),
                       say("[S2] 3 visits.")])
    s = agent.new_session()
    agent.turn(s, "Which patients have type 2 diabetes?")
    out = agent.turn(s, "what other drugs are they using?")
    prof = next(a for a in out["analysis"] if a["kind"] == "profile")
    assert prof["profile"]["visits"] == 3 and "previous answer" in out["groups"]["S2"]["label"]


def test_not_inside_a_group_is_not_negated_twice():
    from core import research
    raw = {"intent": "list", "groups": [{"name": "A", "concept": "type 2 diabetes"},
                                        {"name": "B", "concept": "not metformin", "terms": ["not metformin", "Glucophage"]}],
           "ops": [{"result": "C", "op": "minus", "left": "A", "right": "B"}]}
    p = research.validate_plan(raw, "diabetics not on metformin")
    assert p["groups"][1]["concept"] == "metformin" and p["groups"][1]["terms"] == ["metformin", "Glucophage"]
    assert p["ops"][0]["op"] == "minus"
    raw["ops"][0]["op"] = "and"  # "A and not-B" means A minus B
    assert research.validate_plan(raw, "diabetics not on metformin")["ops"][0]["op"] == "minus"


def test_they_in_a_new_question_does_not_limit_it():
    from core import research
    raw = {"intent": "list", "groups": [{"name": "A", "concept": "fatigue"}]}
    assert research.validate_plan(raw, "patients who say they feel tired", has_previous=True)["previous"] is False
