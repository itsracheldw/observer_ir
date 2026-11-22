"""Faithfulness check (eval/faithfulness_eval.py): claim splitting, judge verdicts, summary. No data or model needed."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import faithfulness_eval as fe  # noqa: E402


class FakeJudge:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def invoke(self, messages):
        self.prompts.append(messages[0]["content"])
        return type("M", (), {"content": self.reply})()


VISIT = {"doc_id": "V7", "diagnosis": "Type 2 diabetes", "medications": "INSULIN GLARGINE",
         "text": "Uses insulin nightly. Call 215-555-0100 with questions."}


def test_claims_one_per_cited_visit():
    answer = "Top visits:\n- [V7] (affirmed) uses insulin nightly\n- [V9] [V10] both on metformin\nNo citation here"
    assert fe.claims(answer) == [("V7", "(affirmed) uses insulin nightly"), ("V9", "both on metformin"),
                                 ("V10", "both on metformin")]
    assert fe.claims(fe.generate.ABSTAIN) == []


def test_judge_reads_the_verdict_and_sees_a_redacted_visit():
    j = FakeJudge('{"verdict": "supported"}')
    assert fe.judge(j, "on insulin?", "V7", "uses insulin nightly", VISIT) == "supported"
    assert "215-555-0100" not in j.prompts[0] and "INSULIN GLARGINE" in j.prompts[0]
    assert fe.judge(FakeJudge("I think so"), "q", "V7", "c", VISIT) == "unreadable"
    assert fe.judge(FakeJudge('{"verdict": "maybe"}'), "q", "V7", "c", VISIT) == "unreadable"


def test_summary_counts_by_answer_kind():
    s = fe.summarize([{"kind": "model", "verdict": "supported"}, {"kind": "model", "verdict": "partly"},
                      {"kind": "quoted", "verdict": "supported"}])
    assert s["model"]["supported"] == 1 and s["model"]["partly"] == 1 and s["quoted"]["supported"] == 1
