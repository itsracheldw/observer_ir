"""Copy Rachel's confirmed visits (data/silver_standard.jsonl) into golden-set questions that had no labels.

    python eval/import_silver_standard.py           # show what it would change
    python eval/import_silver_standard.py --write   # write data/golden_set.jsonl

Only questions with no structured field (empty labels) are filled, each from the silver questions that ask the same
thing; a question keeps its split (train / dev / test). The label_source starts with "hand", so
eval/structured_labels.py --write and eval/make_split.py leave these questions alone. Silver questions used here are
no longer held out for their split, so eval/silver_eval.py leaves out the ones that now feed train or dev.

Her lists name the visits she confirmed; other visits count as not relevant, as for every golden question. Broad
questions (fatigue, leg swelling) likely have more relevant visits than she listed, so treat their scores as rough.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.data import STRUCTURED as GOLDEN, load_jsonl  # noqa: E402

SILVER = ROOT / "data" / "silver_standard.jsonl"
# golden question -> silver questions with the same meaning (statuses confirmed or partial)
FROM_SILVER = {
    "L32": ["A-NEG-01", "A-CNV-01"],   # denied chest pain (in the note's review of systems; "transcript needed")
    "N01": ["A-REG-11"],               # fatigue
    "N05": ["A-MED-03", "A-NAT-01"],   # statin dose increased; blood-pressure regimen adjusted
    "N06": ["A-CON-03"],               # depression (anxiety: none confirmed)
    "N07": ["A-CON-06", "A-HYB-08"],   # weight-loss counseling
    "N10": ["A-CNV-18"],               # regular alcohol use
    "N13": ["A-REG-13"],               # not taking medicines as prescribed
    "N16": ["A-REG-08"],               # leg swelling
}


def merged(silver, ids):
    labels = {}
    for sid in ids:
        for v, rel in silver[sid]["expected_output"].items():
            labels[v] = max(labels.get(v, 0), rel)
    return labels


def used_for(split_of):
    """Silver question ids that now feed a golden question in one of the given splits."""
    golden = {e["id"]: e for e in load_jsonl(GOLDEN)}
    return {sid for gid, sids in FROM_SILVER.items() if golden[gid]["split"] in split_of
            and golden[gid].get("label_source", "").startswith("hand: Rachel") for sid in sids}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    silver = {e["id"]: e for e in load_jsonl(SILVER)}
    golden = load_jsonl(GOLDEN)
    for e in golden:
        if e["id"] not in FROM_SILVER:
            continue
        labels = merged(silver, FROM_SILVER[e["id"]])
        if e["expected_output"] and not e.get("label_source", "").startswith("hand: Rachel"):
            print(f"{e['id']}: already labeled ({e['label_source'][:40]}…), left alone")
            continue
        partial = any(silver[s]["status"] == "partial" for s in FROM_SILVER[e["id"]])
        e["expected_output"] = labels
        e["label_source"] = (f"hand: Rachel's silver standard ({', '.join(FROM_SILVER[e['id']])})"
                             + ("; transcript not yet checked" if partial else ""))
        print(f"{e['id']} [{e['split']}] {sorted(v for v, r in labels.items() if r)}")
    if a.write:
        with open(GOLDEN, "w", encoding="utf-8") as f:
            for e in golden:
                f.write(json.dumps(e) + "\n")
        print(f"wrote {GOLDEN.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
