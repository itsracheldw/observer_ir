"""Metrics, statistics, hypotheses, merge, results and outputs (brief steps 10-13)."""
import json

import numpy as np
import pandas as pd
import pytest

from observer_eval.eval import stats
from observer_eval.eval.condensed import condense
from observer_eval.eval.metrics import metrics_for, metrics_matrix


def test_metrics_hand_worked():
    m = metrics_for([0, 1, 0, 1], 2)
    assert m["AP"] == pytest.approx((1 / 2 + 2 / 4) / 2)
    assert m["RR"] == 0.5 and m["R-prec"] == 0.5 and m["P@10"] == 0.2 and m["R@10"] == 1.0
    idcg = 1 + 1 / np.log2(3)
    assert m["nDCG@10"] == pytest.approx((1 / np.log2(3) + 1 / np.log2(5)) / idcg)
    assert metrics_for([0, 0], 1)["RR"] == 0.0
    with pytest.raises(ValueError):
        metrics_for([0], 0)


def test_metrics_matrix_matches_scalar():
    rng = np.random.default_rng(1)
    mat = np.stack([rng.permutation([1, 1, 0, 0, 0, 1, 0]) for _ in range(20)])
    v = metrics_matrix(mat, 3)
    for i in range(20):
        s = metrics_for(mat[i], 3)
        for k in s:
            assert v[k][i] == pytest.approx(s[k])


def test_condense_removes_unsure_and_unjudged():
    visits, rel, R = condense([1, 2, 3, 4], {1: -1, 2: 1, 3: 0})
    assert visits == [2, 3] and R == 1
    v2, rel2, R2 = condense([1, 2, 3], {1: -1, 2: 1, 3: 0}, unsure_as=1)
    assert R2 == 2 and v2 == [1, 2, 3]


def test_random_baseline_expected_value():
    from observer_eval.eval.random_baseline import random_baseline
    pq, ranges, means = random_baseline({"Q": ([1, 2], {1: 1, 2: 0}, 1)}, {"Q": "T"}, 2000, 5980)
    assert pq["Q"]["AP"] == pytest.approx(0.75, abs=0.03)
    lo, hi = ranges["T"]["AP"]
    assert lo == 0.5 and hi == 1.0


def test_holm_and_sign_flip_and_wtl():
    adj = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)
    p = stats.sign_flip_p(np.ones(12) * 0.1, 5000, 5980)
    assert p < 0.002
    assert stats.sign_flip_p(np.zeros(5), 1000, 1) == 1.0
    assert stats.wins_ties_losses([0.1, 0, -0.2, 0.3]) == (2, 1, 1)
    idx = stats.bootstrap_indices(8, 500, 5980)
    m, lo, hi = stats.mean_ci(np.arange(8.0), idx)
    assert lo <= m <= hi


def test_hypotheses_rules():
    from observer_eval.eval.hypotheses import check_all
    rows, qrows = [], []
    for t, qt in (("NEG01", "NEG"), ("ABB01", "ABB"), ("PLN01", "PLN"), ("LNL01", "LNL")):
        for m, base in (("S1", 0.5), ("S2", 0.5), ("S3", 0.5), ("S4", 0.5), ("S5a", 0.5), ("S5b", 0.5)):
            ap = base + (0.2 if m == "S2" and qt in ("NEG", "ABB") else 0) + (0.3 if m == "S5a" and qt == "LNL" else 0)
            rows.append({"model": m, "topic_id": t, "question_type": qt, "topic_area": "x", "AP": ap})
            for w, adj in (("clinical", 0.1), ("lay", 0.0), ("misspelling", 0.0), ("shorthand", 0.05),
                           ("long_sentence", 0.1)):
                extra = 0.1 if m == "S2" and w == "shorthand" else 0
                qrows.append({"model": m, "topic_id": t, "wording": w, "AP": ap + adj + extra})
    h = check_all(pd.DataFrame(rows), pd.DataFrame(qrows))
    assert h["wording"]["held"] is True
    assert h["s2_negation_shorthand"]["held"] is True
    assert h["s5_long_inferential_S5a"]["held"] is True and h["s5_long_inferential_S5b"]["held"] is False


def test_merge_refuses_mismatched_runs(cfg, tmp_path):
    from observer_eval.config import load_config
    from observer_eval.merge import MergeError, merge
    c = load_config(overrides={"paths": {"results_root": str(tmp_path)}})
    with pytest.raises(MergeError):
        merge(c)
    for tag, commit, key in (("run1", "a" * 40, "k1"), ("run2", "b" * 40, "k2")):
        d = tmp_path / "runs" / tag
        d.mkdir(parents=True)
        (d / f"{tag}_done.json").write_text(json.dumps({"git_commit": commit, "passages_key": key, "fake_models": True,
                                                        "first": None, "ce_top_visits": 20, "models": []}))
    with pytest.raises(MergeError) as e:
        merge(c)
    assert "commits" in str(e.value) and "passages" in str(e.value)


def test_full_pipeline_outputs(full_run, cfg):
    from pathlib import Path
    from observer_eval.report.outputs_list import OUTPUTS
    root = Path(cfg.paths.results_root)
    missing = [p for p, req, _, _ in OUTPUTS if req and not (root / p).exists()]
    assert not missing, missing
    comps = pd.read_csv(root / "stats" / "comparisons.csv")
    ap = comps[comps.metric == "AP"]
    assert list(ap["id"]) == ["C1", "C2", "C3", "C4", "C5a", "C5b"]
    assert (ap.p_holm >= ap.p_raw - 1e-12).all() and ap.p_holm.le(1).all()
    summ = pd.read_csv(root / "scores" / "summary.csv")
    assert set(summ.model) == {"S1", "S2", "S3", "S4", "S5a", "S5b", "random"}
    assert (summ.ci_low <= summ["mean"] + 1e-12).all() and (summ["mean"] <= summ.ci_high + 1e-12).all()
    grid = pd.read_csv(root / "stats" / "pairwise_grid.csv")
    assert len(grid) == 15
    rk = pd.read_csv(root / "stats" / "rank_probabilities.csv")
    assert rk.p_first.sum() >= 0.999
    rt = pd.read_csv(root / "safety" / "red_team.csv")
    assert not rt[(rt.model.isin(["S5a", "S5b"])) & (rt.query_id == "RT05")].scored.any()
    assert rt[(rt.model == "S1") & (rt.query_id == "RT05")].scored.all()
    deck = json.loads((root / "deck" / "deck_inputs.json").read_text())
    assert deck["fake_models"] is True and deck["slide17_overall"]["headline"]["best_model"]
    assert len(deck["slide18_tests"]) == 6
    assert deck["slide4_data_and_labels"]["n_visits"] == 6
    # every placeholder in the deck and the technical report has a filled key (audit of both documents)
    for key in ("slide4_corpus_detail", "slide7_why_not_sql", "slide9_passages", "slide15_example_wordings",
                "slide20_wording_drops", "slide22_ranking", "slide23_quality_vs_cost", "slide23_recommended",
                "slide24_works_well", "slide24_known_failure", "slide25_safety", "slide25_red_team_counts",
                "report3_label_reliability", "report3_input_size", "report_versions", "report7_pairwise_grid",
                "report7_leaders", "report8_tests_other_metrics", "report8_table6_findings",
                "report9_table7_seconds", "report9_measured_runs", "report10_errors",
                "report10_disagreement_top5", "appendix_A_models", "appendix_B_sensitivity"):
        assert deck.get(key) not in (None, [], {}), key
    assert len(deck["slide15_example_wordings"]["wordings"]) == 5
    assert {r["run"] for r in deck["report9_measured_runs"]} >= {"run1", "run2"}
    assert set(deck["report8_table6_findings"]) >= {"negation", "demographic", "red_team", "ties", "length",
                                                     "unsure", "one_relevant", "privacy"}
    man = json.loads((root / "manifest" / "manifest.json").read_text())
    assert man["metrics_cross_check"]["max_diff"] == 0
    assert "FIXTURE RUN" in (root / "deck" / "deck_inputs.md").read_text()


def test_results_refuse_missing_models(cfg, tmp_path):
    from observer_eval.config import load_config
    from observer_eval.infra.guards import InputError
    from observer_eval.results import run_results
    c = load_config(overrides={"paths": {"results_root": str(tmp_path)}})
    with pytest.raises(InputError):
        run_results(c, log=lambda m: None)


def test_results_refuse_labels_for_other_visits(full_run, cfg, tmp_path):
    """A label file that doesn't judge every ranked visit (e.g. from another data copy) stops the results."""
    import pandas as pd
    from observer_eval.config import load_config
    from observer_eval.infra.guards import InputError
    from observer_eval.results import run_results
    df = pd.read_csv(cfg.paths.labels).drop(columns=["visit_6"])
    p = tmp_path / "labels.csv"
    df.to_csv(p, index=False)
    with pytest.raises(InputError, match="same visits"):
        run_results(load_config(overrides={"paths": {"labels": str(p)}}), log=lambda m: None)


def test_merge_refuses_runs_that_read_different_query_files(full_run, cfg, tmp_path):
    import json
    import shutil
    from pathlib import Path
    from observer_eval.config import load_config
    from observer_eval.merge import MergeError, merge
    src = Path(cfg.paths.results_root) / "runs"
    dst = tmp_path / "runs"
    for tag in ("run1", "run2"):
        shutil.copytree(src / tag, dst / tag)
    f = dst / "run2" / "run2_done.json"
    d = json.loads(f.read_text())
    d["inputs"]["queries"] = "0" * 64
    f.write_text(json.dumps(d))
    with pytest.raises(MergeError, match="different queries files"):
        merge(load_config(overrides={"paths": {"results_root": str(tmp_path)}}))
