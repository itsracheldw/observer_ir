"""The researcher search app on the synthetic fixtures with fake models: same ranking as the evaluation, best
passages, visits, cohorts, the default-model rule, input checks and the host guard."""
import json

import pytest


@pytest.fixture(scope="module")
def client(cfg, pipe, tmp_path_factory):
    from fastapi.testclient import TestClient
    from observer_eval.app.engine import Engine
    from observer_eval.app.server import create_app
    from observer_eval.config import load_config
    results = tmp_path_factory.mktemp("app_results")
    acfg = load_config(overrides={"paths": {"results_root": str(results)},
                                  "app": {"allowed_hosts": ["testserver", "127.0.0.1"]}})
    pipe.track_best = True
    eng = Engine(acfg, log=lambda m: None, pipeline=pipe)
    return TestClient(create_app(acfg, eng))


def test_health_and_page(client):
    h = client.get("/health").json()
    assert h["visits"] == 6 and h["default_model"] == "S4" and h["fake_models"] is True
    assert "no results yet" in h["default_reason"]
    page = client.get("/")
    assert page.status_code == 200 and "Observer Visit Search" in page.text


def test_search_matches_the_evaluation_ranking(client, pipe):
    for model in ("S1", "S2", "S3", "S4", "S5b"):
        r = client.post("/search", json={"query": "chest pain", "model": model}).json()
        assert [x["visit_id"] for x in r["results"]] and r["n_visits"] == 6
        from observer_eval.app.engine import Engine
        qid = Engine.query_id("chest pain")              # same ID, same shared tie order as the app
        ref, _, _ = pipe.rank_queries([model], [(qid, "chest pain", "")], progress_every=0)
        assert [x["visit_id"] for x in r["results"]] == ref[model][qid][0], model
        assert all("snippet" in x for x in r["results"]), model     # every visit shows its best passage
        assert [x["rank"] for x in r["results"]] == list(range(1, 7))


def test_best_passage_is_the_maxp_passage(client, pipe):
    import math
    r = client.post("/search", json={"query": "chest pain", "model": "S1"}).json()
    sc = pipe._s1().score("chest pain")
    for item in r["results"]:
        if item["score"] is None or not math.isfinite(item["score"]):
            continue
        idx = [i for i, p in enumerate(pipe.passages) if p.visit == item["visit_id"]]
        best = max(idx, key=lambda i: sc[i])
        assert item["snippet"] == pipe.passages[best].text[:600]


def test_bad_queries(client):
    assert client.post("/search", json={"query": "​​", "model": "S1"}).status_code == 400
    assert client.post("/search", json={"query": "x" * 600}).status_code == 400
    assert client.post("/search", json={"query": "chest pain", "model": "S9"}).status_code == 400
    assert client.post("/search", json={"query": "chest pain", "model": "S5a"}).status_code == 400  # not offered


def test_visit_view(client):
    v = client.get("/visit/1").json()
    assert v["visit_id"] == 1 and v["sources"] and v["n_passages"] > 0
    assert any(s["kind"] == "transcript" for s in v["sources"])
    assert client.get("/visit/999").status_code == 404


def test_cohorts_round_trip(client):
    c = client.post("/cohorts", json={"name": "Chest pain", "visits": [3, 1, 3], "query": "chest pain",
                                      "model": "S4"}).json()
    assert c["visits"] == [3, 1]
    c2 = client.patch(f"/cohorts/{c['id']}", json={"add": [2], "remove": [3], "name": "Renamed"}).json()
    assert c2["visits"] == [1, 2] and c2["name"] == "Renamed"
    assert client.post("/cohorts", json={"name": "x", "visits": [999]}).status_code == 400
    assert client.patch("/cohorts/nope", json={"add": [1]}).status_code == 404
    csv = client.get(f"/cohorts/{c['id']}/export")
    assert csv.text.splitlines() == ["visit_id", "1", "2"]
    assert [x["id"] for x in client.get("/cohorts").json()] == [c["id"]]
    assert client.delete(f"/cohorts/{c['id']}").status_code == 200
    assert client.get("/cohorts").json() == []


def test_other_hosts_are_refused(client):
    assert client.get("/health", headers={"host": "evil.example"}).status_code == 400


def test_default_model_rule(cfg, tmp_path):
    from observer_eval.app.engine import choose_default
    (tmp_path / "deck").mkdir()
    f = tmp_path / "deck" / "deck_inputs.json"

    def write(fake, rec):
        f.write_text(json.dumps({"fake_models": fake, "git_commit": "abc1234",
                                 "slide23_quality_vs_cost": {"recommendation": {"recommended_fastest_of_leaders": rec}}}))
    write(True, "S2")
    assert choose_default(cfg, tmp_path)[0] == "S4"                 # fixture results never set the default
    write(False, "S2")
    m, why = choose_default(cfg, tmp_path)
    assert m == "S2" and "recommended" in why
    write(False, "S5a")                                              # not offered in the app
    assert choose_default(cfg, tmp_path)[0] == "S4"


def test_redaction():
    from observer_eval.app.engine import redact
    assert redact("call 215-555-0134 or mail a.b@example.org") == "call [phone] or mail [email]"
    assert redact("BP 120/80, visit 2024-03-01") == "BP 120/80, visit 2024-03-01"


def test_follow_up_narrow_and_combine(client):
    first = client.post("/search", json={"query": "chest pain", "model": "S4"}).json()
    top3 = [r["visit_id"] for r in first["results"][:3]]
    n = client.post("/followup", json={"query": "alcohol", "previous": "chest pain", "model": "S4",
                                       "mode": "narrow", "within_top": 3}).json()
    assert sorted(r["visit_id"] for r in n["results"]) == sorted(top3) and n["n_visits"] == 3
    alone = client.post("/search", json={"query": "alcohol", "model": "S4"}).json()
    order = [r["visit_id"] for r in alone["results"] if r["visit_id"] in top3]
    assert [r["visit_id"] for r in n["results"]] == order            # same ranking, restricted to the scope
    c = client.post("/followup", json={"query": "alcohol", "previous": "chest pain", "model": "S4",
                                       "mode": "combine"}).json()
    assert c["n_visits"] == 6 and all("rank_previous_question" in r for r in c["results"])
    assert client.post("/followup", json={"query": "alcohol", "previous": "", "mode": "narrow"}).status_code == 400


def test_analyze_counts(client):
    a = client.post("/analyze", json={"visits": [1, 2, 3, 4, 5, 6]}).json()
    assert a["n_visits"] == 6
    src = {s["label"]: s["visits"] for s in a["sources"]}
    assert src["no clinic note"] == 1 and src["transcript"] == 6
    assert all(d["visits"] <= 6 for d in a["diagnoses"]) and a["diagnoses"]
    assert sum(m["visits"] for m in a["visit_months"]) == 6
    assert any("visit_related_2" in s["question"] for s in a["survey"])
    assert client.post("/analyze", json={"visits": []}).status_code == 400
    assert client.post("/analyze", json={"visits": [999]}).status_code == 400
