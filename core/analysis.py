"""Cohort analytics for research questions that one search can't answer: who is in a group of visits, how two groups
differ, and what co-occurs with a condition.

Everything here is computed from structured fields (sex, age, visit year, coded diagnoses, medication orders,
transcript present), never from note text, and is deterministic: the language model asks for a profile or a comparison
through a tool and reports the numbers it gets back, it never does the arithmetic itself. Counts describe the visits a
search found in this export (about 100 visits), not rates in any population; every result says so.
"""
import re
from collections import Counter

from core import generate

AGE_BANDS = [("<40", 0, 39), ("40-54", 40, 54), ("55-64", 55, 64), ("65-74", 65, 74), ("75+", 75, 200)]
CAVEAT = "counts among the visits found in this export, not rates in a population"
_DOSE = re.compile(r"\s+\d.*$")
_FORM = re.compile(r"\b(tablet|tab|capsule|cap|oral|solution|injection|inhaler|pen|er|hcl|xr|dr|sr|mg|mcg)\b.*$", re.I)


def drug_name(description):
    """'ATORVASTATIN CALCIUM 40 MG TABLET' -> 'atorvastatin calcium': the words before the dose or form."""
    name = _FORM.sub("", _DOSE.sub("", description or "")).strip(" ,-").lower()
    return name or (description or "").strip().lower()


def diagnoses(v):
    """(name, ICD-10 code) pairs of a visit, from the coded conditions."""
    pairs = v.get("conditions") or []
    if pairs:
        return [(n or c, c) for n, c in pairs if n or c]
    names = [x.strip() for x in (v.get("diagnosis") or "").split(";") if x.strip()]
    codes = [x.strip() for x in (v.get("icd_code") or "").split(";")]
    return [(n, codes[i] if i < len(codes) else "") for i, n in enumerate(names)]


def medications(v):
    return sorted({drug_name(m) for m in (v.get("medications") or "").split(";") if m.strip()})


def band(age):
    if age is None:
        return "unknown"
    return next((name for name, lo, hi in AGE_BANDS if lo <= age <= hi), "unknown")


def _top(counter, n, total):
    return [{"name": generate.redact(k), "count": c, "share": round(c / total, 3)} for k, c in counter.most_common(n)]


def profile(visits, ids, top=8):
    """Who is in a group of visits: size, sex, age, year, transcripts, most common coded diagnoses and medications."""
    vs = [visits[i] for i in ids if i in visits]
    n = len(vs)
    if not n:
        return {"visits": 0, "patients": 0, "caveat": CAVEAT}
    ages = sorted(v["age"] for v in vs if v.get("age") is not None)
    dx = Counter()
    for v in vs:  # count each diagnosis once per visit, labeled "name (code)"
        dx.update({f"{name} ({code})" if code else name for name, code in diagnoses(v)})
    meds = Counter(m for v in vs for m in medications(v))
    return {
        "visits": n,
        "patients": len({v.get("patient_id") or v["doc_id"] for v in vs}),
        "sex": dict(Counter(v.get("sex") or "unknown" for v in vs)),
        "age": {"median": ages[len(ages) // 2] if ages else None, "min": ages[0] if ages else None,
                "max": ages[-1] if ages else None,
                "bands": {name: sum(band(v.get("age")) == name for v in vs) for name, _, _ in AGE_BANDS}},
        "years": dict(sorted(Counter((v.get("visit_date") or "")[:4] or "unknown" for v in vs).items())),
        "transcripts": sum(bool(v.get("has_transcript")) for v in vs),
        "top_diagnoses": _top(dx, top, n),
        "top_medications": _top(meds, top, n),
        "caveat": CAVEAT,
    }


def compare(visits, ids_a, ids_b, top=8):
    """Two groups side by side, plus the diagnoses and medications whose share differs most between them."""
    pa, pb = profile(visits, ids_a, top=50), profile(visits, ids_b, top=50)
    out = {"a": profile(visits, ids_a, top), "b": profile(visits, ids_b, top), "caveat": CAVEAT, "differences": {}}
    for key in ("top_diagnoses", "top_medications"):
        sa = {x["name"]: x["share"] for x in pa.get(key, [])}
        sb = {x["name"]: x["share"] for x in pb.get(key, [])}
        diffs = [{"name": k, "a": sa.get(k, 0.0), "b": sb.get(k, 0.0), "diff": round(sa.get(k, 0.0) - sb.get(k, 0.0), 3)}
                 for k in set(sa) | set(sb)]
        out["differences"][key] = sorted(diffs, key=lambda d: -abs(d["diff"]))[:top]
    both = set(ids_a) & set(ids_b)
    out["overlap"] = len(both)
    return out


def combine(a, b, op):
    """Set logic on two groups of visit IDs, keeping the first group's order: and, or, minus."""
    if op == "and":
        keep = set(b)
        return [x for x in a if x in keep]
    if op == "or":
        return list(dict.fromkeys(list(a) + list(b)))
    if op == "minus":
        drop = set(b)
        return [x for x in a if x not in drop]
    raise ValueError("op must be 'and', 'or' or 'minus'")


def profile_text(label, p, limit=6):
    """A short plain-text summary of a profile for the model to read and report."""
    if not p.get("visits"):
        return f"{label}: no visits."
    sex = ", ".join(f"{k} {c}" for k, c in sorted(p["sex"].items()))
    age = p["age"]
    bands = ", ".join(f"{k} {c}" for k, c in age["bands"].items() if c)
    dx = "; ".join(f"{d['name']} {d['count']}" for d in p["top_diagnoses"][:limit]) or "-"
    meds = "; ".join(f"{m['name']} {m['count']}" for m in p["top_medications"][:limit]) or "-"
    return (f"{label}: {p['visits']} visits, {p['patients']} patients ({CAVEAT}). Sex: {sex}. Age median {age['median']} "
            f"(range {age['min']}-{age['max']}; {bands}). With a transcript: {p['transcripts']}. "
            f"Most common coded diagnoses: {dx}. Most common medications: {meds}.")


def catalog(visits, top=None):
    """Every coded diagnosis in the data with how many visits and patients have it, and the medications ordered: so a
    researcher can see what the dataset can answer. Structured fields only."""
    dx_visits, dx_patients, med_visits = Counter(), {}, Counter()
    codes = {}
    for v in visits.values():
        pid = v.get("patient_id") or v["doc_id"]
        seen = set()
        for name, code in diagnoses(v):
            key = (name or code).strip()
            if not key or key.lower() in seen:
                continue
            seen.add(key.lower())
            dx_visits[key] += 1
            dx_patients.setdefault(key, set()).add(pid)
            if code:
                codes.setdefault(key, code)
        med_visits.update(set(medications(v)))
    dx = [{"name": generate.redact(k), "code": codes.get(k, ""), "visits": n, "patients": len(dx_patients[k])}
          for k, n in dx_visits.most_common(top)]
    meds = [{"name": generate.redact(k), "visits": n} for k, n in med_visits.most_common(top)]
    by_patient = Counter(v.get("patient_id") or v["doc_id"] for v in visits.values())
    return {"visits": len(visits), "patients": len(by_patient), "multi_visit_patients": sum(c > 1 for c in by_patient.values()),
            "diagnoses": dx, "medications": meds}


def timeline(visits, ids, max_patients=15):
    """Patient histories for a group: each patient's visits in the whole export, in date order, marking the visits in
    the group, plus the group's visits per month. Most patients here have one visit, so this says how many have more."""
    group = set(ids)
    by_patient = {}
    for v in visits.values():
        by_patient.setdefault(v.get("patient_id") or v["doc_id"], []).append(v)
    patients = []
    for pid in dict.fromkeys(visits[i].get("patient_id") or i for i in ids if i in visits):
        vs = sorted(by_patient.get(pid, []), key=lambda v: v.get("visit_date") or "")
        patients.append({"id": pid, "sex": vs[0].get("sex") if vs else "",
                         "visits": [{"id": v["doc_id"], "date": v.get("visit_date") or "", "age": v.get("age"),
                                     "in_group": v["doc_id"] in group,
                                     "diagnoses": [generate.redact(n) for n, _ in diagnoses(v)][:4],
                                     "medications": len(medications(v))} for v in vs]})
    patients.sort(key=lambda p: (-len(p["visits"]), p["visits"][0]["date"] if p["visits"] else ""))
    months = Counter((visits[i].get("visit_date") or "")[:7] for i in ids if i in visits)
    return {"patients": patients[:max_patients], "shown": min(len(patients), max_patients), "total_patients": len(patients),
            "multi_visit_patients": sum(len(p["visits"]) > 1 for p in patients),
            "by_month": dict(sorted((k, n) for k, n in months.items() if k)), "caveat": CAVEAT}
