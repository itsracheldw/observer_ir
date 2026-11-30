"""Silver labeling: agreement statistics and the judge -> report -> write flow with fake judges."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import silver_label as sl  # noqa: E402

DATA = (ROOT / "data" / "Tables" / "note.csv").exists()


def test_kappa_and_alpha_known_values():
    assert sl.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert abs(sl.cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-9          # chance-level agreement
    assert sl.krippendorff_alpha([[1, 1], [0, 0], [1, 1, 1]]) == 1.0
    # Krippendorff (2011) style check: two raters, one disagreement in five binary items
    a = sl.krippendorff_alpha([[1, 1], [0, 0], [1, 0], [0, 0], [1, 1]])
    assert 0.55 < a < 0.75


class FakeJudge:
    """Says relevant when every content word of the question's key term appears in the note."""
    def __init__(self, strict):
        self.strict = strict

    def invoke(self, messages):
        p = messages[0]["content"]
        q = p.split("Question: ", 1)[1].split("\n", 1)[0].lower()
        note = p.split("Note:\n", 1)[1].lower()
        key = "insulin" if "insulin" in q else q.split()[-1].strip("?")
        hit = key in note and (not self.strict or note.count(key) >= 2)
        return SimpleNamespace(content=json.dumps({"relevant": int(hit), "evidence": key if hit else "", "confidence": "high"}),
                               usage_metadata={"input_tokens": 1000, "output_tokens": 20})


@pytest.mark.skipif(not DATA, reason="needs data/Tables")
def test_judge_report_write_flow(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sl, "SILVER", tmp_path)
    monkeypatch.setattr(sl, "CACHE", tmp_path / "judgments.jsonl")
    monkeypatch.setattr(sl, "ROOT", tmp_path)
    (tmp_path / "results").mkdir()
    judges = {"fake:lenient": FakeJudge(False), "fake:strict": FakeJudge(True)}
    monkeypatch.setattr(sl, "make_judge", lambda spec, t: (judges[spec], spec, (1.0, 5.0)))
    visits = sl.load_visits()
    examples = [e for e in sl.load_jsonl(sl.GOLDEN) if e["id"] in ("L16", "N09")]
    sl.cmd_judge(SimpleNamespace(judges=list(judges), passes=1, all=False, yes=True), examples, visits)
    lines = (tmp_path / "judgments.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) > 20 and all(json.loads(l)["label"] in (0, 1) for l in lines)
    n = len(lines)
    sl.cmd_judge(SimpleNamespace(judges=list(judges), passes=1, all=False, yes=True), examples, visits)  # resumes: no new work
    assert len((tmp_path / "judgments.jsonl").read_text(encoding="utf-8").splitlines()) == n
    sl.cmd_report(SimpleNamespace(human_sample=10, human=None), examples, visits)
    out = capsys.readouterr().out
    assert "Krippendorff's alpha" in out and list(tmp_path.glob("human_sample_*.csv"))
    sl.cmd_write(SimpleNamespace(human=None, dry_run=True), examples, visits)
    assert "would update 2 questions" in capsys.readouterr().out
