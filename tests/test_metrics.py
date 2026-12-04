"""Every metric of protocol 4.1 on small hand-worked examples (checklist step 7). Visit IDs are made-up numbers."""
import math

import pytest

from eval import metrics

# Ranking 5 visits; visits 2 and 4 are relevant (R = 2): relevant at ranks 2 and 4.
RANKED = [1, 2, 3, 4, 5]
EXPECTED = {2: 1, 4: 1}


def test_average_precision_by_hand():
    # precision at rank 2 = 1/2, at rank 4 = 2/4; mean over R = 2 -> 0.5
    assert metrics.average_precision(RANKED, EXPECTED) == pytest.approx(0.5)
    assert metrics.average_precision([2, 4, 1, 3, 5], EXPECTED) == pytest.approx(1.0)
    assert metrics.average_precision([1, 3, 5, 2, 4], EXPECTED) == pytest.approx((1 / 4 + 2 / 5) / 2)


def test_unranked_relevant_visit_adds_zero_to_ap():
    assert metrics.average_precision([2, 1], EXPECTED) == pytest.approx(1.0 / 2)


def test_r_precision_by_hand():
    assert metrics.r_precision(RANKED, EXPECTED) == pytest.approx(0.5)      # top 2 holds visit 2 only
    assert metrics.r_precision([4, 2, 1], EXPECTED) == pytest.approx(1.0)


def test_ndcg_by_hand():
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert metrics.ndcg_at_k(RANKED, EXPECTED, 10) == pytest.approx(dcg / idcg)


def test_precision_recall_rr_by_hand():
    assert metrics.precision_at_k(RANKED, EXPECTED, 10) == pytest.approx(0.2)   # divided by k, not by list length
    assert metrics.recall_at_k(RANKED, EXPECTED, 3) == pytest.approx(0.5)
    assert metrics.recall_at_k(RANKED, EXPECTED, 50) == pytest.approx(1.0)
    assert metrics.reciprocal_rank(RANKED, EXPECTED) == pytest.approx(0.5)


def test_no_relevant_visit_gives_zero_not_an_error():
    for f in (metrics.average_precision, metrics.r_precision, metrics.reciprocal_rank):
        assert f(RANKED, {}) == 0.0


def test_condense_drops_unsure_visits():
    ranked, expected = metrics.condense(RANKED, {1: "-1", 2: "1", 3: "0", 4: 1, 5: -1})
    assert ranked == [2, 3, 4] and expected == {2: 1, 4: 1}
    assert metrics.average_precision(ranked, expected) == pytest.approx((1 + 2 / 3) / 2)


def test_score_query_uses_the_output_names():
    from pipeline import config
    assert tuple(metrics.score_query(RANKED, EXPECTED)) == config.METRICS
