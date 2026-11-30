"""Silver labels from structured fields: the labeling method used since the first version of the golden set.

A visit is relevant (1) to a question when the visit's own structured record shows the concept: an ICD-10 diagnosis
code, a medication order, an order (referral, immunization, imaging), or a vital sign. Everything else is 0. The
rule for each question is written here, so the labels can be checked and regenerated from the tables at any time.

Questions that no structured field can answer (documented denials, counseling, side effects, social history without
a code) keep empty labels and are skipped by the evaluation scripts, or take hand labels via eval/import_labels.py.

    python eval/structured_labels.py --check          # regenerate and compare with data/golden_set.jsonl
    python eval/structured_labels.py --write          # write the labels into data/golden_set.jsonl
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.data import STRUCTURED as GOLDEN, TABLES, clean, load_jsonl, load_visits, read_table  # noqa: E402

# medication name lists used by the order rules (generic and brand names as they appear in orders).
# Supplies (pen needles, syringes, lancets) never count as the drug. Loop diuretics (furosemide etc.) are not counted
# as blood-pressure medicines, as in the original labels: they are mostly ordered for fluid, not pressure.
SUPPLY = r"NEEDLE|SYRINGE|LANCET|STRIP|ALCOHOL PAD|SHARPS"
INSULIN = r"INSULIN|LANTUS|GLARGINE|LISPRO|ASPART|HUMALOG|NOVOLOG|BASAGLAR|TOUJEO|LEVEMIR|DETEMIR|TRESIBA|DEGLUDEC"
GLP1 = r"OZEMPIC|WEGOVY|SEMAGLUTIDE|MOUNJARO|ZEPBOUND|TIRZEPATIDE|TRULICITY|DULAGLUTIDE|VICTOZA|LIRAGLUTIDE|RYBELSUS|BYETTA|EXENATIDE"
GLP1_INJECTABLE = r"OZEMPIC|WEGOVY|MOUNJARO|ZEPBOUND|TIRZEPATIDE|TRULICITY|DULAGLUTIDE|VICTOZA|LIRAGLUTIDE|BYETTA|EXENATIDE|SEMAGLUTIDE.*(INJ|PEN|SOPN)"
ANTICOAG = r"APIXABAN|ELIQUIS|RIVAROXABAN|XARELTO|WARFARIN|COUMADIN|JANTOVEN|DABIGATRAN|PRADAXA|EDOXABAN|SAVAYSA|ENOXAPARIN|LOVENOX"
ANTIHTN = (r"LISINOPRIL|ENALAPRIL|RAMIPRIL|BENAZEPRIL|QUINAPRIL|LOSARTAN|VALSARTAN|OLMESARTAN|IRBESARTAN|TELMISARTAN|"
           r"CANDESARTAN|AMLODIPINE|NIFEDIPINE|DILTIAZEM|VERAPAMIL|HYDROCHLOROTHIAZIDE|HCTZ|CHLORTHALIDONE|INDAPAMIDE|"
           r"METOPROLOL|CARVEDILOL|ATENOLOL|BISOPROLOL|NEBIVOLOL|PROPRANOLOL|LABETALOL|HYDRALAZINE|CLONIDINE|"
           r"SPIRONOLACTONE|DOXAZOSIN|TERAZOSIN|ENTRESTO|SACUBITRIL")
OPIOID = r"OXYCODONE|HYDROCODONE|TRAMADOL|MORPHINE|CODEINE|FENTANYL|HYDROMORPHONE|TAPENTADOL|BUPRENORPHINE|METHADONE|PERCOCET|NORCO"


def build_facts(tables=TABLES):
    """Per visit: ICD codes, diagnosis names, medication orders, other orders (type, description), blood pressures."""
    keep = {v["doc_id"] for v in load_visits(tables)}
    f = defaultdict(lambda: {"icd": [], "dx": [], "meds": [], "orders": [], "bp": []})
    for r in read_table(tables, "condition_occurrence"):
        d = f[f"V{r['visit_occurrence_id']}"]
        d["icd"].append(clean(r["concept_code"]).upper())
        d["dx"].append(clean(r["condition_source_value"]).upper())
    for r in read_table(tables, "drug_exposure"):
        f[f"V{r['visit_occurrence_id']}"]["meds"].append(clean(r["description"]).upper())
    for r in read_table(tables, "procedure_occurrence"):
        f[f"V{r['visit_occurrence_id']}"]["orders"].append((clean(r["name"]).upper(), clean(r["description"]).upper()))
    for r in read_table(tables, "measurement"):
        try:
            f[f"V{r['visit_occurrence_id']}"]["bp"].append((float(r["bp_systolic"]), float(r["bp_diastolic"])))
        except (TypeError, ValueError):
            pass
    return {k: v for k, v in f.items() if k in keep}


# ---- rule helpers: each returns a function of one visit's facts -------------------------------------------------
def icd(*prefixes):
    return lambda v: any(c.startswith(p) for c in v["icd"] for p in prefixes)


def med(pattern):
    return lambda v: any(re.search(pattern, m) and not re.search(SUPPLY, m) for m in v["meds"])


def order(kind, pattern=r"."):
    return lambda v: any(k == kind and re.search(pattern, d) for k, d in v["orders"])


def dx(pattern):
    return lambda v: any(re.search(pattern, d) for d in v["dx"])


def high_bp(v):
    return any(s >= 140 or d >= 90 for s, d in v["bp"])


def any_of(*rules):
    return lambda v: any(r(v) for r in rules)


def all_of(*rules):
    return lambda v: all(r(v) for r in rules)


# question id -> (rule, label_source text shown in the golden set)
RULES = {
    "L01": (icd("I10"), "ICD I10"),
    "L02": (icd("E11"), "ICD E11"),
    "L03": (icd("R73"), "ICD R73"),
    "L04": (icd("E03"), "ICD E03"),
    "L05": (icd("E66"), "ICD E66"),
    "L06": (icd("M25.56", "M17"), "ICD M25.56x or M17"),
    "L07": (icd("G47.33"), "ICD G47.33"),
    "L08": (icd("I10"), "ICD I10"),
    "L09": (icd("E11"), "ICD E11"),
    "L10": (icd("K21"), "ICD K21"),
    "L11": (icd("E78"), "ICD E78"),
    "L12": (icd("J44", "J42"), "ICD J44 or J42"),
    "L13": (icd("G47.33"), "ICD G47.33"),
    "L14": (icd("I25"), "ICD I25"),
    "L15": (med(r"METFORMIN"), "order METFORMIN"),
    "L16": (med(INSULIN), "order for insulin (Lantus, glargine, lispro, aspart)"),
    "L17": (med(r"STATIN"), "order for a *STATIN"),
    "L18": (med(r"LEVOTHYROXINE"), "order LEVOTHYROXINE"),
    "L19": (med(GLP1), "order for Ozempic, Mounjaro, Trulicity or generic GLP-1"),
    "L20": (med(ANTICOAG), "order for apixaban, rivaroxaban, warfarin or brand names"),
    "L21": (icd("Z12.11"), "ICD Z12.11"),
    "L22": (icd("Z87.891"), "ICD Z87.891"),
    "L23": (icd("I25.2"), "ICD I25.2"),
    "L24": (icd("Z86.718"), "ICD Z86.718"),
    "L25": (icd("Z86.73"), "ICD Z86.73"),
    "L26": (high_bp, "measurement table BP >= 140/90"),
    "L27": (all_of(icd("I10"), high_bp), "ICD I10 and BP >= 140/90"),
    "L28": (any_of(icd("E11.65"), dx(r"UNCONTROLLED.*DIABET|DIABET.*UNCONTROLLED")), "ICD E11.65 or an 'uncontrolled' diabetes diagnosis"),
    "L29": (med(r"LEVOTHYROXINE"), "order LEVOTHYROXINE"),
    "L30": (med(f"{INSULIN}|{GLP1_INJECTABLE}"), "order for insulin or an injectable GLP-1"),
    "L31": (all_of(icd("I10"), med(ANTIHTN)), "ICD I10 and an antihypertensive order"),
    # newer questions, same method where a structured field exists
    "N03": (order("REFERRAL"), "REFERRAL order (consult to a specialist or service)"),
    "N08": (any_of(icd("Z23"), order("IMMUNIZATION/INJECTION", r"VAC|IMMUNIZATION")), "ICD Z23 or an immunization order"),
    "N09": (icd("G47.0", "F51.0"), "ICD G47.0x or F51.0x (insomnia)"),
    "N12": (icd("R06.0"), "ICD R06.0x (dyspnea / shortness of breath)"),
    "N14": (any_of(icd("Z12.31"), order("IMAGING", r"MAMMO")), "ICD Z12.31 or a mammogram order"),
    "N15": (icd("R51", "G43", "G44"), "ICD R51, G43 or G44 (headache, migraine)"),
    "N17": (med(OPIOID), "order for an opioid (tramadol, methadone, oxycodone, hydrocodone, ...)"),
}
NO_FIELD = "no structured field answers this: hand labels only (eval/import_labels.py)"


def labels(facts):
    return {qid: ({d: 1 for d in sorted(facts, key=lambda x: int(x[1:])) if rule(facts[d])}, src)
            for qid, (rule, src) in RULES.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare the rules with the labels in the golden set")
    ap.add_argument("--write", action="store_true", help="write the rule labels into the golden set")
    ap.add_argument("--golden", default=str(GOLDEN))
    a = ap.parse_args()
    new = labels(build_facts())
    rows = load_jsonl(a.golden)
    diffs = 0
    print("| Question | Rule | Relevant visits | Matches golden set |")
    print("|---|---|---|---|")
    for e in rows:
        if e["id"] not in new:
            print(f"| {e['id']} | {NO_FIELD} | {len(e['expected_output'])} | - |")
            continue
        lab, src = new[e["id"]]
        human = e.get("label_source", "").startswith("hand")
        same = set(lab) == {d for d, g in e["expected_output"].items() if g}
        if not same and e["expected_output"] and not human:
            diffs += 1
            extra, missing = set(lab) - set(e["expected_output"]), set(e["expected_output"]) - set(lab)
            note = f"no: +{sorted(extra)} -{sorted(missing)}"
        else:
            note = "yes" if same else ("new" if not e["expected_output"] else "hand labels kept")
        print(f"| {e['id']} | {src} | {len(lab)} | {note} |")
        if a.write and not human:
            e["expected_output"], e["label_source"] = lab, src
    for e in rows:
        if a.write and e["id"] not in new and not e["expected_output"]:
            e["label_source"] = NO_FIELD
    if a.write:
        with open(a.golden, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(e) + "\n" for e in rows)
        print(f"\nwrote {a.golden}")
    print(f"\n{diffs} previously labeled questions differ from the rules")
    return 1 if a.check and diffs else 0


if __name__ == "__main__":
    sys.exit(main())
