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


def _agent(script, tags=False, visits=None):
    pytest.importorskip("langchain")
    from core import lc_agent as lc
    from core.retrieval import SYSTEMS, Searcher
    from tests.test_lc_agent import FakeToolModel
    model = FakeToolModel(script=script, seen=[])
    vs = visits or VISITS
    return lc.ToolAgent(Searcher(vs, SYSTEMS["observer_sparse"]), {x["doc_id"]: x for x in vs}, "test", chat_model=model,
                        context={"tag_mentions": tags}), model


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
    out = agent.turn(s, "which of these patients take a statin")
    assert out["plan"]["previous"] is True and out["groups"]["S3"]["size"] == 1  # statin within the 3 diabetic visits
    assert set(out["ranked_ids"]) <= {"V1", "V2", "V4"}


def test_drug_follow_up_profiles_the_previous_group_without_a_new_plan():
    from tests.test_lc_agent import say
    agent, _ = _agent([plan(intent="list", groups=[{"name": "A", "concept": "type 2 diabetes", "terms": ["E11"]}]),
                       say("[S1] 3 visits."), say("[S2] drugs.")])
    s = agent.new_session()
    agent.turn(s, "Which patients have type 2 diabetes?")
    out = agent.turn(s, "what other drugs are these patients using")
    assert out["action"] == "research" and out["plan"]["intent"] == "profile" and out["plan"]["previous"] is True
    assert set(out["ranked_ids"]) == {"V1", "V2", "V4"}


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


# ---- the model's mention tags (structured output) ----------------------------------------------------------------
TAGGED = VISITS + [
    # the NegEx-style rule reads this as a mention; only reading it shows it's an option discussed, not a statin taken
    v(6, "Fatigue", "", "M", 50, "We talked about a statin as an option if lipids rise next year.", "R53.83"),
    v(7, "Hyperlipidemia", "", "F", 66, "Started atorvastatin last month, tolerating it well.", "E78.5"),
]


def test_model_tags_remove_a_mention_the_rule_misses():
    from tests.test_lc_agent import say
    tags = say('{"tags": [{"id": "V6", "status": "hypothetical", "why": "statin discussed as a future option"},'
               ' {"id": "V7", "status": "current", "why": "started atorvastatin"}]}')
    agent, _ = _agent([plan(intent="list", groups=[{"name": "A", "concept": "statin",
                                                    "terms": ["statin", "atorvastatin"]}]), tags, say("[S1] visits.")],
                      tags=True, visits=TAGGED)
    out = agent.turn(agent.new_session(), "Which patients are on a statin?")
    ids = set(out["ranked_ids"])
    assert "V6" not in ids and {"V1", "V7"} <= ids  # V1 has an order: no reading needed; V7 read and kept
    rep = out["mention_tags"][0]
    assert rep["read"] == 2 and [(r["id"], r["status"]) for r in rep["removed"]] == [("V6", "hypothetical")]
    card = next(r for r in out["results"] if r["doc_id"] == "V7")
    assert card["tag"]["status"] == "current"


def test_tags_outside_the_fixed_set_are_ignored():
    from core import research
    from tests.test_lc_agent import FakeToolModel, say
    m = FakeToolModel(script=[say('{"tags": [{"id": "V6", "status": "maybe"}, {"id": "V99", "status": "negated"},'
                                  ' {"id": "V7", "status": "past", "why": "stopped it"}]}')], seen=[])
    got = research.tag_mentions(m, "statin", [("V6", "…"), ("V7", "…")])
    assert got == {"V7": {"status": "past", "why": "stopped it"}}
    bad = FakeToolModel(script=[say("not json")], seen=[])
    assert research.tag_mentions(bad, "statin", [("V6", "…")]) == {}  # the rule's decision stands


# ---- vocabularies pulled from public sources -----------------------------------------------------------------------
@pytest.fixture
def vocab(tmp_path, monkeypatch):
    import json
    from core import knowledge
    (tmp_path / "drug_classes.json").write_text(json.dumps({
        "HMG-CoA Reductase Inhibitor": ["atorvastatin", "rosuvastatin"], "GLP-1 Receptor Agonist": ["semaglutide"]}))
    (tmp_path / "brands.json").write_text(json.dumps({"atorvastatin": ["Lipitor"], "semaglutide": ["Ozempic", "Wegovy"]}))
    (tmp_path / "abbreviations.json").write_text(json.dumps({"HTN": ["hypertension", "hantaan virus"],
                                                            "DM": ["diabetes mellitus", "dextromethorphan"]}))
    monkeypatch.setenv("OBSERVER_VOCAB_DIR", str(tmp_path))
    knowledge.reset()
    yield knowledge
    monkeypatch.delenv("OBSERVER_VOCAB_DIR")
    knowledge.reset()


def test_drug_class_named_by_the_model_brings_its_drugs_and_brands(vocab):
    terms, added = vocab.expand_drug_terms("statin", ["statin", "HMG-CoA reductase inhibitors"])
    assert {"atorvastatin", "rosuvastatin", "Lipitor"} <= set(terms) and "Lipitor" in added
    terms, _ = vocab.expand_drug_terms("GLP-1 drug", ["GLP-1 agonist"])  # all the term's words in one class name
    assert {"semaglutide", "Ozempic", "Wegovy"} <= set(terms)
    assert vocab.expand_drug_terms("x", ["inhibitor"])[1] == []  # one word names no class
    assert "RxClass" in vocab.status()


def test_abbreviation_senses_go_to_the_planner(vocab):
    from core import research
    from tests.test_lc_agent import FakeToolModel, say
    assert vocab.abbreviation_hints("which DM patients have htn?").splitlines() == [
        "DM: diabetes mellitus | dextromethorphan", "HTN: hypertension | hantaan virus"]
    assert vocab.abbreviation_hints("who has a cough") == ""
    m = FakeToolModel(script=[say('{"intent": "search", "groups": []}')], seen=[])
    research.llm_plan(m, "patients with HTN", "none", ("", ""))
    assert "HTN: hypertension" in str(m.seen[0])


def test_without_vocabularies_nothing_is_added(tmp_path, monkeypatch):
    from core import knowledge
    monkeypatch.setenv("OBSERVER_VOCAB_DIR", str(tmp_path / "none"))
    knowledge.reset()
    assert knowledge.expand_drug_terms("statin", ["statin"]) == (["statin"], [])
    assert "built-in" in knowledge.status() and knowledge.abbreviation_hints("HTN") == ""
    knowledge.reset()


def test_update_vocab_builds_abbreviations_and_classes(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import update_vocab as uv
    csv_text = ("GroupID|RecordID|SF|SFUI|NormSF|LF|LFUI|NormLF|Source|Modified\n"
                "G1|R1|HTN|S1|htn|hypertension|L1|hypertension|UMLS|\n"
                "G1|R2|HTN|S1|htn|Hypertension|L1|hypertension|Wikipedia|\n"
                "G2|R3|HTN|S1|htn|hantaan virus|L2|hantaan virus|UMLS|\n")
    assert uv.build_abbreviations(csv_text) == {"HTN": ["hypertension", "hantaan virus"]}
    calls = []

    def fake(path, **params):
        calls.append(path)
        if path.endswith("allClasses.json"):
            return {"rxclassMinConceptList": {"rxclassMinConcept": [{"classId": "N1", "className": "HMG-CoA Reductase Inhibitor"}]}}
        if path.endswith("classMembers.json"):
            return {"drugMemberGroup": {"drugMember": [{"minConcept": {"rxcui": "83367", "name": "atorvastatin", "tty": "IN"}}]}}
        return {"relatedGroup": {"conceptGroup": [{"tty": "BN", "conceptProperties": [{"name": "Lipitor"}]}]}}
    monkeypatch.setattr(uv, "get_json", fake)
    uv.pull_rxnorm(tmp_path, workers=1)
    import json
    assert json.loads((tmp_path / "drug_classes.json").read_text()) == {"HMG-CoA Reductase Inhibitor": ["atorvastatin"]}
    assert json.loads((tmp_path / "brands.json").read_text()) == {"atorvastatin": ["Lipitor"]}
    assert not any("V" in c and c.startswith("V") for c in calls)  # only class and concept IDs go to NLM


# ---- tracing ---------------------------------------------------------------------------------------------------
def test_tracing_is_off_by_default_and_hides_content(monkeypatch):
    from core import tracing
    monkeypatch.delenv("OBSERVER_TRACING", raising=False)
    tracing.reset()
    assert tracing.config("x", "abc") == {} and tracing.status() == "off"
    assert tracing.mask({"messages": ["a visit note", {"n": 3}]}) == {"messages": ["[hidden: 12 chars]", {"n": 3}]}
    monkeypatch.setenv("OBSERVER_TRACE_CONTENT", "on")
    monkeypatch.setenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
    monkeypatch.delenv("OBSERVER_ALLOW_REMOTE_LLM", raising=False)
    assert tracing.content_on("langfuse") is False  # remote tracer: content refused without approval
    monkeypatch.setenv("LANGFUSE_HOST", "http://localhost:3000")
    assert tracing.content_on("langfuse") is True and tracing.content_on("langsmith") is False
    assert tracing.log_content(message="q", reply=None) == {"message": "q"}
    monkeypatch.setenv("OBSERVER_TRACE_CONTENT", "off")
    assert tracing.log_content(message="q") == {}
    monkeypatch.setenv("OBSERVER_TRACING", "nonsense")
    tracing.reset()
    assert tracing.status().startswith("off (unknown") and tracing.config("x") == {}
    monkeypatch.delenv("OBSERVER_TRACING")
    tracing.reset()


def test_category_query_file_is_balanced_and_split_by_topic():
    sys.path.insert(0, str(ROOT / "eval"))
    import query_type_eval as q
    from collections import Counter
    from import_category_labels import load_queries
    rows = list(load_queries().values())
    assert len(rows) == 200 and len({r["query_id"] for r in rows}) == 200
    assert Counter(r["category"] for r in rows) == {c: 25 for c in q.CATEGORIES}
    assert Counter(r["wording"] for r in rows) == {w: 40 for w in q.WORDINGS}
    assert set(r["topic_area"] for r in rows) == set(q.TOPIC_AREAS)
    splits = {}
    for r in rows:
        splits.setdefault(r["topic_id"], set()).add(r["split"])
    assert all(len(s) == 1 for s in splits.values()), "every wording of a topic shares a split"
    assert Counter(r["split"] for r in rows) == {"dev": 120, "test": 80}
    m, lo, hi = q.bootstrap([0.0, 1.0, 1.0, 0.0])
    assert m == 0.5 and 0.0 <= lo <= m <= hi <= 1.0
    assert q.bootstrap([0.4] * 5) == (0.4, 0.4, 0.4)
    assert q.ordered(["Negation", "zzz", "Plain condition or finding"], q.CATEGORIES) == [
        "Plain condition or finding", "Negation", "zzz"]


def test_category_labels_import_from_a_sheet(tmp_path):
    sys.path.insert(0, str(ROOT / "eval"))
    import import_category_labels as imp
    sheet = tmp_path / "labels.csv"
    sheet.write_text("query_id,query,visit_3,V7,12,notes\n"
                     "q001,ignored,1,0,unsure,x\n"
                     "Q002,ignored,0,0,0,\n"
                     "Q999,ignored,1,,,\n"
                     "Q003,ignored,1.0,?,0,\n", encoding="utf-8")
    labels = imp.read_labels(sheet)
    assert labels["Q001"] == ({"V3": 1, "V7": 0}, 1)
    assert labels["Q003"] == ({"V3": 1, "V12": 0}, 1)
    queries = imp.load_queries()
    records, report = imp.build(queries, labels)
    assert [e["id"] for e in records] == ["Q001", "Q003"]
    assert report["no_relevant"] == ["Q002"] and report["unknown_ids"] == ["Q999"]
    assert len(report["no_labels"]) == 197
    e = records[0]
    assert e["input"] == queries["Q001"]["query"] and e["split"] == queries["Q001"]["split"]
    assert e["category"] == queries["Q001"]["category"] and e["topic_id"] == queries["Q001"]["topic_id"]
    assert e["restrict_to_export"] and e["unsure"] == 1
    assert imp.visit_id("visit_12") == imp.visit_id("v12") == imp.visit_id(12) == "V12" and imp.visit_id("notes") is None


def test_ranker_folds_keep_every_wording_of_a_topic_together():
    sys.path.insert(0, str(ROOT / "eval"))
    pytest.importorskip("sklearn")
    import train_ranker as tr
    from import_category_labels import load_queries
    dev = [{"id": r["query_id"], "topic_id": r["topic_id"]} for r in load_queries().values() if r["split"] == "dev"]
    folds = tr.topic_folds(dev)
    assert len(folds) == 5 and sorted(q for f in folds for q in f) == sorted(e["id"] for e in dev)
    topic = {e["id"]: e["topic_id"] for e in dev}
    seen = {}
    for i, f in enumerate(folds):
        for q in f:
            assert seen.setdefault(topic[q], i) == i
    assert tr.topic_folds(dev) == folds  # fixed seed


def test_per_category_cap_spreads_over_topics_and_wordings():
    from collections import Counter
    sys.path.insert(0, str(ROOT / "eval"))
    from core.data import per_category
    from import_category_labels import load_queries
    dev = [{"id": r["query_id"], **r} for r in load_queries().values() if r["split"] == "dev"]
    kept = per_category(dev, 5)
    assert len(kept) == 40 and set(Counter(e["category"] for e in kept).values()) == {5}
    assert {e["topic_id"] for e in kept} == {e["topic_id"] for e in dev}  # every dev topic is represented
    assert len({e["wording"] for e in kept}) == 5
    assert per_category(dev, None) == dev and per_category(dev, 5) == per_category(dev, 5)
    three = per_category(dev, 3)
    assert len(three) == 24 and {e["topic_id"] for e in three} == {e["topic_id"] for e in dev}
    assert set(Counter(e["wording"] for e in three).values()) <= {4, 5, 6} and len({e["wording"] for e in three}) == 5


def test_research_turn_tokens_count_toward_the_spending_cap():
    from tests.test_lc_agent import say
    agent, _ = _agent([plan(intent="list", groups=[{"name": "A", "concept": "type 2 diabetes", "terms": ["E11"]}]),
                       say("[S1] 3 visits.")])
    agent.price = (10.0, 50.0)  # $ per million tokens; the fake model reports 100 in / 20 out per call
    out = agent.turn(agent.new_session(), "Which patients have type 2 diabetes?")
    assert out["tokens"] == {"input": 200, "output": 40}  # the plan and the summary
    assert out["cost_usd"] == round(200 / 1e6 * 10 + 40 / 1e6 * 50, 6) and agent.spent == out["cost_usd"]


def test_filter_follow_ups_narrow_the_previous_research_group():
    from tests.test_lc_agent import say
    agent, _ = _agent([plan(intent="list", groups=[{"name": "A", "concept": "type 2 diabetes", "terms": ["E11"]}])]
                      + [say("[S1] visits.")] * 5)
    s = agent.new_session()
    agent.turn(s, "Which patients have type 2 diabetes?")  # V1 (F, 64), V2 (M, 58), V4 (M, 49)
    steps = [("only women", ["V1"]), ("what about men?", ["V2", "V4"]), ("over 50", ["V2"]), ("any sex", ["V1", "V2"])]
    for question, want in steps:
        out = agent.turn(s, question)
        assert out["action"] == "research" and sorted(out["ranked_ids"]) == want, question
