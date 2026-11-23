"""Rachel's reviewed silver standard (data/silver_standard.jsonl) and eval/silver_eval.py. No records needed."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import silver_eval  # noqa: E402

ROWS = [json.loads(l) for l in open(ROOT / "data" / "silver_standard.jsonl", encoding="utf-8")]


def test_file_holds_questions_and_visit_ids_only():
    allowed = {"id", "input", "category", "status", "modified", "expected_output", "source", "bucket", "label_source"}
    assert len(ROWS) == 140 and len({r["id"] for r in ROWS}) == 140
    for r in ROWS:
        assert set(r) == allowed
        assert r["status"] in {"confirmed", "partial", "survey_only", "unlabeled"}
        assert all(re.fullmatch(r"V\d{1,3}", v) and rel in (0, 1) for v, rel in r["expected_output"].items())
        assert (r["status"] == "unlabeled") == (not r["expected_output"])
    assert sum(r["status"] == "confirmed" for r in ROWS) == 102


def test_explicit_negative_is_kept():
    neg = next(r for r in ROWS if r["id"] == "A-NEG-04")
    assert neg["expected_output"] == {"V9": 1, "V2": 0}


def test_restrict_drops_visits_not_in_the_export():
    ex = [{"id": "a", "expected_output": {"V1": 1, "V500": 1}}, {"id": "b", "expected_output": {"V500": 1}}]
    kept, dropped = silver_eval.restrict(ex, {"V1", "V2"})
    assert [e["id"] for e in kept] == ["a"] and kept[0]["expected_output"] == {"V1": 1} and dropped == 2


def test_agreement_counts():
    silver = [{"id": "A-CON-01", "expected_output": {"V1": 1, "V2": 1, "V3": 1}}]
    golden = [{"id": "L01", "expected_output": {"V2": 1, "V3": 1, "V4": 1, "V5": 0}}]
    row = silver_eval.agreement(silver, golden)["A-CON-01 / L01"]
    assert (row["both"], row["silver only"], row["rules only"]) == (2, 1, 1) and row["Jaccard"] == 0.5
    assert "| A-CON-01 / L01 | 2 | 1 | 1 | 0.50 |" in silver_eval.agreement_table({"A-CON-01 / L01": row})


def test_golden_questions_filled_from_silver_keep_their_split():
    import import_silver_standard as imp
    golden = {e["id"]: e for e in (json.loads(l) for l in open(ROOT / "data" / "golden_set.jsonl", encoding="utf-8"))}
    silver = {r["id"]: r for r in ROWS}
    for gid, sids in imp.FROM_SILVER.items():
        e = golden[gid]
        assert e["label_source"].startswith("hand: Rachel") and e["expected_output"] == imp.merged(silver, sids)
    assert golden["N06"]["split"] == "test" and golden["L32"]["split"] == "train" and golden["N01"]["split"] == "dev"


def test_make_split_does_not_reshuffle():
    import make_split
    golden = [json.loads(l) for l in open(ROOT / "data" / "golden_set.jsonl", encoding="utf-8")]
    assert make_split.split(golden) == {e["id"]: e["split"] for e in golden}
