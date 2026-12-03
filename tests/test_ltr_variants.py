"""The context-aware feature set: mention counts are tied to the context the question asks for."""
from core import ltr
from core.retrieval import SYSTEMS, Searcher


def _visit(i, text):
    return {"doc_id": f"V{i}", "text": text, "diagnosis": "", "medications": "", "icd_code": "", "visit_date": "2024-01-01",
            "sex": "F", "age": 50, "person_id": i}


VISITS = [_visit(1, "Patient has chest pain on exertion."), _visit(2, "Denies chest pain. Knee pain."),
          _visit(3, "Mother had chest pain."), _visit(4, "Hypertension follow up, no chest pain")]


def _rows(query):
    return {r["doc_id"]: r["features"] for r in ltr.candidates(Searcher(VISITS, {**SYSTEMS["observer_sparse"]}), query, depth=100)}


def test_plain_question_counts_only_affirmed_mentions_as_asked():
    f = _rows("patients with chest pain")
    assert f["V1"]["ctx_asked"] > 0 and f["V1"]["affirmed_plain"] > 0
    assert f["V2"]["ctx_asked"] == 0 and f["V2"]["ctx_other"] > 0 and f["V2"]["affirmed_plain"] == 0


def test_denial_question_counts_denials_as_asked():
    f = _rows("which patients denied chest pain")
    assert f["V2"]["ctx_asked"] > 0 and f["V1"]["ctx_asked"] == 0
    assert all(x["affirmed_plain"] == 0 for x in f.values())


def test_variant_features_and_depth_round_trip():
    feats = ltr.variant_features("context+mean", "qwen3")
    assert "affirmed" not in feats and "ctx_asked" in feats and feats[-1] == "dense_mean_rel"
    assert ltr.variant_features("context+mean", None) == ltr.VARIANTS["context"]
    rows = {"q": list(ltr.candidates(Searcher(VISITS, {**SYSTEMS["observer_sparse"]}), "chest pain", depth=100))}
    spec = ltr.fit(rows, {"q": {"V1": 1}}, features=ltr.variant_features("context"), depth=100)
    assert spec["depth"] == 100 and ltr.Ranker(spec).rank(rows["q"])
