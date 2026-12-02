"""Research questions answered by plan -> execute -> write, instead of letting a small model drive many tools.

A 7B local model chooses badly among many tools (seen on the real data: it ran one plain search for "Compare patients
on a GLP-1 drug with diabetic patients who are not" and answered "no matching visits", and looped on "Why were statins
changed or stopped" until the step limit). So for a research question:

1. **Plan.** Rules read the common shapes of research questions into a small plan (compare A with B, A but not B,
   compare women and men with A, profile A, why was X changed or stopped). Only when no rule matches is the model asked
   for the same plan as one JSON object, which is validated.
2. **Execute.** Code builds the groups (S1, S2, ...), combines, profiles and compares them (core/analysis.py, coded
   fields only) and collects evidence passages. Deterministic: the same question gives the same numbers.
3. **Write.** The model writes a short summary from the results. It is kept only if every number in it appears in the
   results and every citation ([S1], [V12]) exists; otherwise a template summary is shown.

Drug classes ("GLP-1 drug", "blood pressure medication", "statins") are matched against each visit's medication orders
and text by the drug names below, because one synonym search can't cover a class.
"""
import json
import re

from core import analysis, clinical, generate

# drug class -> names (generic and brand); a class concept builds its group from medication orders and text
DRUG_CLASSES = {
    "GLP-1 drug": ["semaglutide", "ozempic", "wegovy", "rybelsus", "liraglutide", "victoza", "saxenda", "dulaglutide",
                   "trulicity", "tirzepatide", "mounjaro", "zepbound", "exenatide", "byetta", "bydureon"],
    "blood pressure medication": [
        "lisinopril", "enalapril", "ramipril", "benazepril", "quinapril", "fosinopril", "losartan", "valsartan",
        "olmesartan", "irbesartan", "telmisartan", "candesartan", "amlodipine", "nifedipine", "diltiazem", "verapamil",
        "hydrochlorothiazide", "hctz", "chlorthalidone", "indapamide", "metoprolol", "carvedilol", "atenolol",
        "propranolol", "labetalol", "nebivolol", "bisoprolol", "spironolactone", "clonidine", "hydralazine", "entresto"],
    "statin": ["atorvastatin", "lipitor", "rosuvastatin", "crestor", "simvastatin", "zocor", "pravastatin",
               "lovastatin", "pitavastatin", "statin"],
    "blood thinner": ["apixaban", "eliquis", "rivaroxaban", "xarelto", "warfarin", "coumadin", "dabigatran", "pradaxa",
                      "edoxaban", "enoxaparin", "lovenox", "clopidogrel", "plavix"],
    "SSRI": ["sertraline", "zoloft", "fluoxetine", "prozac", "escitalopram", "lexapro", "citalopram", "celexa",
             "paroxetine", "paxil", "fluvoxamine"],
    "beta blocker": ["metoprolol", "carvedilol", "atenolol", "propranolol", "labetalol", "nebivolol", "bisoprolol"],
    "proton pump inhibitor": ["omeprazole", "prilosec", "pantoprazole", "protonix", "esomeprazole", "nexium",
                              "lansoprazole", "rabeprazole", "dexlansoprazole"],
    "insulin": ["insulin", "glargine", "lantus", "basaglar", "tresiba", "degludec", "lispro", "humalog", "aspart",
                "novolog", "levemir", "detemir"],
}
CLASS_CUES = [
    ("GLP-1 drug", r"\bglp-?1\b|\bglp1\b|semaglutide class"),
    ("blood pressure medication", r"\b(blood pressure|bp|antihypertensive|hypertension)\s*(med|meds|medication|medications|drug|drugs|medicine)\b|\bantihypertensives?\b"),
    ("statin", r"\bstatins?\b"),
    ("blood thinner", r"\bblood thinners?\b|\banticoagulants?\b"),
    ("SSRI", r"\bssris?\b"),
    ("beta blocker", r"\bbeta[- ]?blockers?\b"),
    ("proton pump inhibitor", r"\bppis?\b|\bproton pump inhibitors?\b"),
]
ADJECTIVES = {"diabetic": "diabetes", "hypertensive": "hypertension", "depressed": "depression", "obese": "obesity",
              "asthmatic": "asthma"}
_EDGE = (r"^(?:(?:the|a|an|any|all|those|these|patients?|visits?|people|adults?|who|that|which|are|were|is|have|has|had|"
         r"with|on|taking|using|prescribed|of|among|for)\s+)+|(?:\s+(?:patients?|visits?|people|drugs?|medications?|"
         r"across visits|in these visits|in the visits|in this group))+$")
CHANGE_CUES = r"\b(stop\w*|discontinu\w*|switch\w*|chang\w*|increas\w*|decreas\w*|titrat\w*|held|hold|side effects?|intoleran\w*|cost|afford\w*|nause\w*|diarrh\w*|myalgi\w*|reason\w*)\b"
KINDS = {"compare", "compare_rest", "sexes", "exclude", "both", "profile", "evidence"}


def drug_class(text):
    t = (text or "").lower()
    return next((name for name, pat in CLASS_CUES if re.search(pat, t)), None)


def _simple(text):
    cls = drug_class(text)
    if cls:
        return cls
    t = re.sub(r"[?.!,;:]+$", "", (text or "").strip().lower())
    t = re.sub(r"\b(patients?|visits?|people|persons?|individuals?)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    for _ in range(3):
        t = re.sub(_EDGE, "", t).strip()
    return " ".join(ADJECTIVES.get(w, w) for w in t.split()).strip()


def clean_concept(text):
    """'patients on a GLP-1 drug' -> 'GLP-1 drug' (a class), 'diabetic patients' -> 'diabetes', 'diabetic patients on
    metformin' -> 'diabetes + metformin' (both: a group is the visits in each part)."""
    t = re.sub(r"[?.!,;:]+$", "", (text or "").strip().lower())
    parts = re.split(r"\s+(?:on|taking|using|with|who have|who has|that have)\s+(?:an?\s+|any\s+)?", t, maxsplit=1)
    if len(parts) == 2:
        left, right = _simple(parts[0]), _simple(parts[1])
        if left and right:
            return f"{left} + {right}"
    return _simple(t)


def parse_plan(message):
    """A plan from the question's wording, or None. {kind, a, b?, question?, sex_a?, sex_b?}."""
    m = (message or "").strip()
    low = m.lower()
    pats = [
        ("sexes", r"compare\s+(?:women|females?)\s+(?:and|with|to|vs\.?|versus)\s+(?:men|males?)\s+(?:with|who have|on|among|in)\s+(.+)"),
        ("sexes", r"compare\s+(?:men|males?)\s+(?:and|with|to|vs\.?|versus)\s+(?:women|females?)\s+(?:with|who have|on|among|in)\s+(.+)"),
        ("compare_rest", r"compare\s+(.+)\s+(?:with|to|versus|vs\.?|against)\s+(.+?)\s+(?:who|that)\s+(?:are|were|do|did)\s*(?:not|n't)\b.*"),
        ("compare", r"compare\s+(.+)\s+(?:versus|vs\.?|compared to|against)\s+(.+)"),
        ("compare", r"compare\s+(.+)\s+and\s+(.+)"),
        ("compare", r"compare\s+(.+)\s+(?:with|to)\s+(.+)"),
        ("compare", r"(.+?)\s+(?:versus|vs\.?)\s+(.+)"),
        ("exclude", r"among\s+(.+?),?\s+(?:which|who|how many)\s+(?:are|were|have|had|do|did)\s*(?:not|n't)\s+(?:on\s+|taking\s+|have\s+)?(?:any\s+)?(.+)"),
        ("both", r"among\s+(.+?),?\s+(?:which|who|how many)\s+(?:are|were|have|had)\s+(?:on\s+|taking\s+|also\s+)?(?:any\s+)?(.+)"),
        ("exclude", r"(.+?)\s+(?:who are not on|not on|not taking|without|but not|excluding|except)\s+(?:any\s+)?(.+)"),
        ("evidence", r"why\s+(?:was|were|is|are|did|do)\s+(.+?)\s+(?:changed|stopped|discontinued|switched|increased|decreased|held|started)\b.*"),
        ("profile", r"(?:what|which)\s+(?:other\s+)?(?:conditions|diagnoses|medications|drugs|comorbidities)\s+.*?(?:among|with|in|for)\s+(.+)"),
        ("profile", r"(?:profile|describe|characteri[sz]e|summari[sz]e)\s+(.+)"),
        ("profile", r"what do\s+(.+?)\s+have in common"),
        ("profile", r"(?:most common|typical|in common)\b.*?(?:among|with|in|for)\s+(.+)"),
    ]
    for kind, pat in pats:
        hit = re.search(pat, low)
        if not hit:
            continue
        parts = [clean_concept(g) for g in hit.groups()]
        if any(not p or len(p) < 2 for p in parts):
            continue
        plan = {"kind": kind, "a": parts[0], "b": parts[1] if len(parts) > 1 else None, "question": None}
        if kind == "evidence":
            plan["question"] = m
        return plan
    return None


PLAN_PROMPT = """Turn the researcher's question into a plan for analysing groups of clinic visits. Reply with ONE JSON object
and nothing else: {"kind": ..., "a": ..., "b": ...}.
kind is one of:
- "compare": compare group a with group b
- "compare_rest": compare group a with the visits in group b that are NOT in a (e.g. GLP-1 users vs other diabetics)
- "sexes": compare women and men within group a
- "exclude": visits in group a that are not in group b
- "both": visits in both a and b
- "profile": describe group a (who they are, their other diagnoses and medications)
- "evidence": find what the visits in group a say about the question (reasons, side effects, changes)
a and b are short clinical concepts such as "type 2 diabetes", "statin", "GLP-1 drug", "blood pressure medication",
"denied chest pain". Use null for b when it is not needed.
Question: """


def plan_from_model(model, message):
    """The model's plan for a question no rule matched, validated; None if unusable."""
    try:
        out = model.invoke([{"role": "user", "content": PLAN_PROMPT + message}])
        text = out.content if isinstance(out.content, str) else "".join(
            b.get("text", "") for b in out.content if isinstance(b, dict))
        raw = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
    except Exception:  # noqa: BLE001 - no plan: the caller falls back to ordinary search
        return None
    kind = str(raw.get("kind", "")).strip()
    a, b = clean_concept(str(raw.get("a") or "")), clean_concept(str(raw.get("b") or "")) if raw.get("b") else None
    if kind not in KINDS or not a or (kind in ("compare", "compare_rest", "exclude", "both") and not b):
        return None
    return {"kind": kind, "a": a, "b": b, "question": message if kind == "evidence" else None}


def class_terms(concept):
    return DRUG_CLASSES.get(concept)


def concept_terms(concept):
    """Words that count as a mention of a concept: a drug class's names, or the concept's synonym group."""
    terms = class_terms(concept)
    if terms:
        return terms
    groups, words = clinical.query_concepts(concept)
    out = [t for i in groups for t in clinical.SYNONYMS[i]]
    return out or ([" ".join(words)] if words else [concept])


def _has(text, terms):
    t = text.lower()
    return any(re.search(r"(?<![a-z0-9])" + re.escape(term.lower()) + r"(?![a-z0-9])", t) for term in terms)


def _term_re(terms):
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(t.lower()) for t in terms) + r")(?![a-z0-9])", re.I)


def _clauses(text):
    """Clauses of a note or transcript, whitespace collapsed; questions dropped (asking is not a mention)."""
    out = []
    for s in re.split(r"(?<=[.;!?])\s+|\n+|\s{3,}|\t+", text or ""):
        s = re.sub(r"\s+", " ", s).strip()
        if s and not s.endswith("?"):
            out.append(s)
    return out


def affirmed_mention(text, terms):
    """True if some clause names a term without a denial or a relative before it ("not on a statin", "statin: not
    indicated", "mother takes warfarin" don't count)."""
    rx = _term_re(terms)
    for c in _clauses(text):
        m = rx.search(c)
        if not m:
            continue
        before, low = c[: m.start()].lower()[-60:], c.lower()
        if re.search(clinical.NEGATION, before) or re.search(clinical.FAMILY, low):
            continue
        if re.search(r"\bnot (?:indicated|taking|on|started|tolerated)\b|\bdeclin\w*|\bnever\b", low):
            continue
        return True
    return False


def class_group(visits, concept, filters, passes):
    """Visits with a medication order of the class, or an affirmed mention of one of its drugs in the text."""
    terms = class_terms(concept)
    return [vid for vid, v in visits.items() if passes(v, filters) and
            (_has(v.get("medications") or "", terms) or affirmed_mention(v.get("text") or "", terms))]


def _window(clause, rx, width=240):
    """The part of a clause around the first term match, so the drug is always in the passage."""
    m = rx.search(clause)
    if not m or len(clause) <= width:
        return clause[:width]
    start = max(0, m.start() - width // 3)
    piece = clause[start: start + width]
    return ("… " if start else "") + piece + (" …" if start + width < len(clause) else "")


def evidence(visits, ids, concept, question, limit=8):
    """For up to `limit` visits: clauses that mention the concept, preferring ones that also give a change or reason."""
    terms = [t for part in concept.split(" + ") for t in concept_terms(part)]
    rx = _term_re(terms)
    found, plain = [], []
    for vid in ids:
        v = visits[vid]
        hits = [c for c in _clauses(v.get("text")) if rx.search(c)]
        # a change or reason close to the drug (within the passage shown), not anywhere in a long clause
        good = [c for c in hits if re.search(CHANGE_CUES, _window(c, rx), re.I)]
        item = {"id": vid, "date": v.get("visit_date"),
                "passages": [generate.redact(_window(c, rx)) for c in (good or hits)[:2]]}
        if good:
            found.append(item)  # visits that state a change or a reason come first
        elif hits:
            plain.append(item)
    return (found + plain)[:limit]


def summary_text(kind, groups, results):
    """Template summary from the executed plan: always correct, used when the model's summary fails a check."""
    lines = []
    for item in results:
        if item["kind"] == "profile":
            lines.append(analysis.profile_text(f"[{item['id']}] {item['label']}", item["profile"]))
        elif item["kind"] == "compare":
            c = item["comparison"]
            lines.append(analysis.profile_text(f"[{item['a']['id']}] {item['a']['label']}", c["a"]))
            lines.append(analysis.profile_text(f"[{item['b']['id']}] {item['b']['label']}", c["b"]))
            dx = "; ".join(f"{d['name']} {round(d['a'] * 100)}% vs {round(d['b'] * 100)}%" for d in c["differences"]["top_diagnoses"][:4])
            meds = "; ".join(f"{d['name']} {round(d['a'] * 100)}% vs {round(d['b'] * 100)}%" for d in c["differences"]["top_medications"][:4])
            lines.append(f"Largest differences, diagnoses: {dx or '-'}. Medications: {meds or '-'}.")
        elif item["kind"] == "evidence":
            for e in item["items"][:6]:
                lines.append(f"[{e['id']}] {e['date']}: {e['passages'][0][:200]}")
    return "\n".join(lines) or generate.ABSTAIN


WRITE_PROMPT = """You summarise results for a clinical researcher. Write 2 to 5 short sentences: the main finding first.
Rules: use ONLY numbers that appear in the results below, exactly as written; cite groups as [S1] and visits as [V12]
exactly as they appear; say these are counts among the visits found, not population rates; no advice; no names.
For evidence, group the reasons you see (e.g. side effects, cost, lab results) and cite the visits for each.
Question: {question}
Results:
{results}"""


def numbers(text):
    return {n.rstrip("%").lstrip("0") or "0" for n in re.findall(r"\d+(?:\.\d+)?%?", text)}


def check_summary(summary, results_text, group_ids, visit_ids):
    """The model's summary is kept only if its numbers and citations all come from the results."""
    if not summary or len(summary) > 1500:
        return "empty or too long"
    cited_v = set(re.findall(r"\[(V\d+)\]", summary))
    cited_s = set(re.findall(r"\[(S\d+)\]", summary))
    if not cited_v and not cited_s:
        return "no citations"
    if cited_v - set(visit_ids) or cited_s - set(group_ids):
        return "cites groups or visits not in the results"
    plain = re.sub(r"\[[VS]\d+\]", "", summary)
    extra = numbers(plain) - numbers(results_text)
    if extra:
        return f"numbers not in the results: {sorted(extra)[:5]}"
    return None


class Kit:
    """Builds and analyses groups of visits for one conversation. Groups live in session["sets"] as visit IDs only."""

    def __init__(self, searcher, visits, sets, max_size=100):
        from core.agent import dynamic_cutoff, passes
        self.searcher, self.visits, self.sets, self.max = searcher, visits, sets, max_size
        self._passes, self._cutoff = passes, dynamic_cutoff
        self.rows = {}  # doc_id -> a result row (for the visit cards)

    def _new(self, ids, label):
        sid = f"S{self.sets.get('_next', 1)}"
        self.sets["_next"] = self.sets.get("_next", 1) + 1
        self.sets[sid] = {"ids": list(ids)[: self.max], "label": label[:160]}
        return sid

    def group(self, concept, sex=None):
        """Every visit that mentions the concept as a current or past fact, or names it in its coded diagnoses or
        medication orders; a drug class by its drug names. Returns the group's ID."""
        from core.agent import _empty_filters
        f = {**_empty_filters(), "sex": sex}
        label = concept + ({"F": ", women", "M": ", men"}.get(sex, ""))
        if " + " in concept:  # "diabetes + metformin": visits in every part
            parts = [self.group(c, sex) for c in concept.split(" + ")]
            ids = self.sets[parts[0]]["ids"]
            for p in parts[1:]:
                ids = analysis.combine(ids, self.sets[p]["ids"], "and")
            for p in parts:
                del self.sets[p]  # the parts are steps, not groups the researcher asked for
            self.sets["_next"] -= len(parts)
            return self._new(ids, label)
        if class_terms(concept):
            ids = class_group(self.visits, concept, f, self._passes)
            for vid in ids:
                self.rows.setdefault(vid, {"doc_id": vid, "score": 0.0, "context": {"affirmed": 1},
                                           "chunk": "\n" + self.visits[vid]["text"][:300]})
            return self._new(ids, label)
        res = [r for r in self.searcher.search(concept, k=max(50, len(self.visits)))
               if self._passes(self.visits[r["doc_id"]], f)]
        intent = clinical.query_intent(concept) & {"negated", "family", "historical"}
        groups, words = clinical.query_concepts(concept)
        for r in res:
            r["context"] = r["context"] or clinical.classify_mentions(self.visits[r["doc_id"]], concept)
        want = intent or {"affirmed", "historical"}

        def coded(d):
            v = self.visits[d]
            return not intent and clinical.find_mention(((v.get("medications") or "") + " ; " + (v.get("diagnosis") or "")).lower(), groups, words)
        keep = [r for r in res if any((r["context"] or {}).get(i, 0) > 0 for i in want) or coded(r["doc_id"])]
        keep = keep or self._cutoff(res)
        for r in keep:
            self.rows.setdefault(r["doc_id"], r)
        return self._new([r["doc_id"] for r in keep], label)

    def combine(self, a, b, op):
        ids = analysis.combine(self.sets[a]["ids"], self.sets[b]["ids"], op)
        word = {"and": "and", "or": "or", "minus": "but not"}[op]
        return self._new(ids, f"{self.sets[a]['label']} {word} {self.sets[b]['label']}")

    def profile(self, sid):
        g = self.sets[sid]
        return {"kind": "profile", "id": sid, "label": generate.redact(g["label"]), "profile": analysis.profile(self.visits, g["ids"])}

    def compare(self, a, b):
        ga, gb = self.sets[a], self.sets[b]
        return {"kind": "compare", "a": {"id": a, "label": generate.redact(ga["label"])},
                "b": {"id": b, "label": generate.redact(gb["label"])},
                "comparison": analysis.compare(self.visits, ga["ids"], gb["ids"])}

    def evidence(self, sid, concept, question):
        return {"kind": "evidence", "id": sid, "label": generate.redact(self.sets[sid]["label"]),
                "question": generate.redact(question or concept),
                "items": evidence(self.visits, self.sets[sid]["ids"], concept, question)}


def execute(kit, plan):
    """Run a plan. Returns (focus group ID, results list for the page, one-line headline)."""
    k, a, b = plan["kind"], plan["a"], plan.get("b")
    if k == "sexes":
        s1, s2 = kit.group(a, "F"), kit.group(a, "M")
        return s1, [kit.compare(s1, s2)], f"Women vs men with {a}: [{s1}] {len(kit.sets[s1]['ids'])} vs [{s2}] {len(kit.sets[s2]['ids'])} visits."
    s1 = kit.group(a)
    n1 = len(kit.sets[s1]["ids"])
    if k == "profile":
        return s1, [kit.profile(s1)], f"[{s1}] {n1} visits with {a}."
    if k == "evidence":
        return s1, [kit.evidence(s1, a, plan.get("question")), kit.profile(s1)], f"[{s1}] {n1} visits with {a}."
    s2 = kit.group(b)
    n2 = len(kit.sets[s2]["ids"])
    if k == "compare":
        return s1, [kit.compare(s1, s2)], f"[{s1}] {n1} visits with {a}; [{s2}] {n2} visits with {b}."
    if k == "compare_rest":
        s3 = kit.combine(s2, s1, "minus")
        n3 = len(kit.sets[s3]["ids"])
        return s1, [kit.compare(s1, s3)], (f"[{s1}] {n1} visits with {a}; [{s3}] {n3} of the {n2} visits with {b} "
                                           f"have no {a}.")
    if k == "exclude":
        s3 = kit.combine(s1, s2, "minus")
        n3 = len(kit.sets[s3]["ids"])
        return s3, [kit.profile(s3)], f"[{s3}] {n3} of the {n1} visits with {a} have no {b} [{s1}]."
    if k == "both":
        s3 = kit.combine(s1, s2, "and")
        n3 = len(kit.sets[s3]["ids"])
        return s3, [kit.profile(s3)], f"[{s3}] {n3} of the {n1} visits with {a} also have {b} [{s1}]."
    raise ValueError(f"unknown plan kind {k!r}")
