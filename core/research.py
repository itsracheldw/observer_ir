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

from core import analysis, clinical, generate, knowledge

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


def evidence(visits, ids, concept, question, limit=8, extra_terms=()):
    """For up to `limit` visits: clauses that mention the concept, preferring ones that also give a change or reason."""
    terms = [t for part in concept.split(" + ") for t in concept_terms(part)] + [t for t in extra_terms if len(t) > 2]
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
        elif item["kind"] == "catalog":
            c = item["catalog"]
            lines.append("Most common coded diagnoses: " + "; ".join(f"{d['name']} ({d['visits']} visits)" for d in c["diagnoses"][:15]) + ".")
            lines.append(f"{c['multi_visit_patients']} patients have more than one visit.")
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


_CODE = re.compile(r"^[A-Z]\d{2}(?:\.\w+)?$")


def term_match(v, terms):
    """A visit names one of the terms: a medication order, a coded diagnosis (name or ICD-10 prefix such as "E11"),
    or an affirmed mention in the text."""
    words = [t.strip() for t in terms if t and len(t.strip()) > 2 and not _CODE.match(t.strip().upper())]
    return coded_hit(v, terms) or (bool(words) and affirmed_mention(v.get("text") or "", words))


def coded_hit(v, terms):
    """A medication order or coded diagnosis (name or ICD-10 prefix) names one of the terms: no reading needed."""
    words = [t.strip() for t in terms if t and len(t.strip()) > 2 and not _CODE.match(t.strip().upper())]
    codes = [t.strip().upper() for t in terms if t and _CODE.match(t.strip().upper())]
    if codes and any(c.upper().startswith(k) for _, c in analysis.diagnoses(v) for k in codes if c):
        return True
    coded = (v.get("medications") or "") + " ; " + "; ".join(n for n, _ in analysis.diagnoses(v))
    return bool(words) and _has(coded, words)


TAG_STATUSES = ("current", "past", "negated", "family", "hypothetical", "unrelated")
TAG_PROMPT = """For each passage from a clinic visit, say how it mentions "{concept}" for THIS patient. Reply with ONE
JSON object and nothing else:
{"tags": [{"id": "V12", "status": "current" | "past" | "negated" | "family" | "hypothetical" | "unrelated",
           "why": "<at most 12 words>"}]}
- current: the patient has it or takes it now (started, continued, prescribed, refilled)
- past: the patient had it or took it before (stopped, resolved, "history of")
- negated: denied, ruled out, absent, not taking, declined
- family: a relative has it, not the patient
- hypothetical: a question, a possibility, a risk, a plan to check, education, a "consider"
- unrelated: the words appear but mean something else
One entry per passage id.
Passages:
{passages}"""


def tag_mentions(model, concept, items, config=None, batch=15):
    """The model's label for each text mention: [(visit ID, passage)] -> {visit ID: {"status", "why"}}, with status
    one of TAG_STATUSES (structured output, checked). IDs it skips or labels outside the set are left out, and the
    caller keeps the rule's decision for them."""
    out = {}
    for i in range(0, len(items), batch):
        part = items[i: i + batch]
        text = "\n".join(f"[{vid}] {generate.redact(p)[:400]}" for vid, p in part)
        try:
            r = model.invoke([{"role": "user", "content": TAG_PROMPT.replace("{concept}", concept[:80]).replace("{passages}", text)}],
                             config=config or None)
            content = r.content if isinstance(r.content, str) else "".join(
                b.get("text", "") for b in r.content if isinstance(b, dict))
            raw = json.loads(re.search(r"\{.*\}", content, re.S).group(0))
        except Exception:  # noqa: BLE001 - model down or not JSON: the rule's decisions stand
            continue
        ids = {vid for vid, _ in part}
        for t in raw.get("tags") or [] if isinstance(raw, dict) else []:
            if isinstance(t, dict) and t.get("id") in ids and t.get("status") in TAG_STATUSES:
                out[t["id"]] = {"status": t["status"], "why": generate.redact(str(t.get("why") or ""))[:120]}
    return out


class Kit:
    """Builds and analyses groups of visits for one conversation. Groups live in session["sets"] as visit IDs only."""

    def __init__(self, searcher, visits, sets, max_size=100, tagger=None, tag_limit=30):
        from core.agent import dynamic_cutoff, passes
        self.searcher, self.visits, self.sets, self.max = searcher, visits, sets, max_size
        self._passes, self._cutoff = passes, dynamic_cutoff
        self.rows = {}  # doc_id -> a result row (for the visit cards)
        # tagger(concept, [(visit ID, passage)]) -> {visit ID: {"status", "why"}}: the model labels each text-only
        # mention (current / past / negated / family / hypothetical / unrelated); None = the NegEx-style rule decides
        self.tagger, self.tag_limit = tagger, tag_limit
        self.tags = {}        # (concept, visit ID) -> the model's tag
        self.tag_report = []  # per group: how many mentions were read and which visits the tags removed

    def group(self, concept, sex=None, terms=None, filters=None, within=None):
        """A group (see _group), then the model reads each visit that is in it only through a text mention and
        labels how it is mentioned; visits whose label doesn't fit the question are removed."""
        sid = self._group(concept, sex, terms, filters, within)
        if self.tagger:
            self._apply_tags(sid, concept, terms or [])
        return sid

    def _passages(self, vid, rx):
        hits = [c for c in _clauses(self.visits[vid].get("text")) if rx.search(c)]
        return " … ".join(_window(c, rx, 200) for c in hits[:2])

    def _apply_tags(self, sid, concept, terms):
        words = [t for part in concept.split(" + ") for t in concept_terms(part)] + [t for t in terms if t and len(t) > 2]
        rx = _term_re(words)
        intent = clinical.query_intent(concept) & {"negated", "family", "historical"}
        want = ({"negated"} if "negated" in intent else {"family"} if "family" in intent else
                {"past"} if "historical" in intent else {"current", "past"})
        text_only = [(vid, self._passages(vid, rx)) for vid in self.sets[sid]["ids"]
                     if not coded_hit(self.visits[vid], words + list(terms))]
        text_only = [(vid, p) for vid, p in text_only if p]
        todo = [(vid, p) for vid, p in text_only if (concept, vid) not in self.tags][: self.tag_limit]
        if todo:
            for vid, tag in self.tagger(concept, todo).items():
                self.tags[(concept, vid)] = tag
        dropped = [{"id": vid, **self.tags[(concept, vid)]} for vid, _ in text_only
                   if (concept, vid) in self.tags and self.tags[(concept, vid)]["status"] not in want]
        if dropped:
            drop = {d["id"] for d in dropped}
            self.sets[sid]["ids"] = [i for i in self.sets[sid]["ids"] if i not in drop]
        self.tag_report.append({"group": sid, "concept": generate.redact(concept), "read": len(text_only),
                                "tagged": sum((concept, vid) in self.tags for vid, _ in text_only),
                                "removed": dropped[:20]})

    def tag_for(self, vid):
        """The model's tag for a visit in any group of this turn (the first one), or None."""
        return next((t for (c, v), t in self.tags.items() if v == vid), None)

    def _new(self, ids, label):
        sid = f"S{self.sets.get('_next', 1)}"
        self.sets["_next"] = self.sets.get("_next", 1) + 1
        self.sets[sid] = {"ids": list(ids)[: self.max], "label": label[:160]}
        return sid

    def _group(self, concept, sex=None, terms=None, filters=None, within=None):
        """Every visit that mentions the concept as a current or past fact, or names it in its coded diagnoses or
        medication orders; a drug class by its drug names (knowledge base). `terms` are the LLM's own expansions of the
        concept (synonyms, brand / generic names, abbreviations, ICD codes): visits whose orders, codes or text name one
        of them are added. `within` limits the group to earlier results. Returns the group's ID."""
        from core.agent import _empty_filters
        f = {**_empty_filters(), **(filters or {}), "sex": sex}
        label = concept + ({"F": ", women", "M": ", men"}.get(sex, "")) + "".join(
            f", {k.replace('_', ' ')} {v}" for k, v in (filters or {}).items() if v is not None)
        if terms or within is not None:
            sid = self._group(concept, sex, None, filters)
            ids = list(self.sets[sid]["ids"])
            del self.sets[sid]
            self.sets["_next"] -= 1
            intent = clinical.query_intent(concept) & {"negated", "family", "historical"}
            if terms and not intent:  # the LLM's expansions: coded orders / diagnoses, ICD prefixes, affirmed mentions
                extra = [vid for vid, v in self.visits.items() if vid not in ids and self._passes(v, f) and
                         term_match(v, terms)]
                for vid in extra:
                    self.rows.setdefault(vid, {"doc_id": vid, "score": 0.0, "context": {"affirmed": 1},
                                               "chunk": "\n" + self.visits[vid]["text"][:300]})
                ids += extra
            if within is not None:
                keep = set(within)
                ids = [i for i in ids if i in keep]
            return self._new(ids, label)
        if " + " in concept:  # "diabetes + metformin": visits in every part
            parts = [self._group(c, sex) for c in concept.split(" + ")]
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

    def evidence(self, sid, concept, question, terms=()):
        items = evidence(self.visits, self.sets[sid]["ids"], concept, question, extra_terms=terms or ())
        if self.tagger:
            todo = [(e["id"], " … ".join(e["passages"])) for e in items if (concept, e["id"]) not in self.tags]
            if todo:
                for vid, tag in self.tagger(concept, todo).items():
                    self.tags[(concept, vid)] = tag
            for e in items:
                e["tag"] = self.tags.get((concept, e["id"]))
        return {"kind": "evidence", "id": sid, "label": generate.redact(self.sets[sid]["label"]),
                "question": generate.redact(question or concept), "items": items}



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


# ---- the LLM planner ----------------------------------------------------------------------------------------------
INTENTS = {"profile", "compare", "evidence", "count", "list", "catalog", "search"}

PLANNER = """You plan how to answer a clinical researcher's question over about 100 recorded clinic visits (coded
diagnoses, medication orders, notes, visit transcripts; a few patients have more than one visit). Reply with ONE JSON
object and nothing else.

Schema:
{"intent": one of "search", "list", "count", "profile", "compare", "evidence", "catalog",
 "groups": [{"name": "A", "concept": "<short clinical concept>",
             "terms": [<6-15 search terms: synonyms, abbreviations, generic AND brand drug names, lay words, ICD-10
                       prefixes like "E11">],
             "sex": "F" | "M" | null, "age_min": int | null, "age_max": int | null,
             "year_from": int | null, "year_to": int | null, "within_previous": true | false}],
 "ops": [{"result": "C", "op": "and" | "or" | "minus", "left": "A", "right": "B"}],
 "target": "<group name the answer is about>", "compare": ["<name>", "<name>"],
 "visits": ["V12", ...], "question": "<what to look for in the text, for evidence>",
 "previous": true | false}

Intents:
- search: a simple lookup or a follow-up that only changes filters or pages ("only women", "over 60", "show me more").
- list / count: which visits or how many visits match (one or more groups, maybe combined with ops).
- profile: who is in a group: sex, ages, other diagnoses, other medications, what they have in common.
- compare: two groups side by side (put both names in "compare").
- evidence: what the notes and conversations say about something across a group: reasons, side effects, changes,
  what patients said ("question" says what to look for).
- catalog: what conditions or medications the dataset covers.
Rules: use "minus" for "not", "without", "who are not on"; use "and" for "who also have"; set sex / age / year only
when the question states them; within_previous = true for "which of them", "among those". "previous" = true when
the question is about the patients of the previous answer ("these patients", "they", "them", "their", "those", "this
group"): the previous answer is then group "P", so groups may be empty (profile / evidence of P) or limited to it.
A group's concept and terms name the thing itself, never "not X": write the negation as a "minus" op. For a drug
class, put its FDA Established Pharmacologic Class name among the terms (e.g. "HMG-CoA Reductase Inhibitor" for
statins, "GLP-1 Receptor Agonist", "Angiotensin Converting Enzyme Inhibitor"): its drugs and brand names are then
added from RxNorm. Use the vocabulary below for terms when it fits.
{abbrev}

Dataset vocabulary (coded diagnoses): {dx}
Dataset vocabulary (medications): {meds}

Earlier in this conversation: {history}

Examples:
Q: Compare patients on a GLP-1 drug with diabetic patients who are not
{"intent": "compare", "groups": [{"name": "A", "concept": "GLP-1 drug", "terms": ["semaglutide", "Ozempic", "Wegovy", "tirzepatide", "Mounjaro", "liraglutide", "dulaglutide", "Trulicity"]}, {"name": "B", "concept": "type 2 diabetes", "terms": ["type 2 diabetes", "T2DM", "diabetes mellitus", "E11"]}], "ops": [{"result": "C", "op": "minus", "left": "B", "right": "A"}], "compare": ["A", "C"], "target": "A"}
Q: Among patients with hypertension, which are not on any blood pressure medication?
{"intent": "list", "groups": [{"name": "A", "concept": "hypertension", "terms": ["hypertension", "HTN", "high blood pressure", "I10"]}, {"name": "B", "concept": "blood pressure medication", "terms": ["lisinopril", "losartan", "amlodipine", "hydrochlorothiazide", "chlorthalidone", "metoprolol", "carvedilol", "olmesartan", "valsartan", "nifedipine"]}], "ops": [{"result": "C", "op": "minus", "left": "A", "right": "B"}], "target": "C"}
Q: Why were statins changed or stopped across visits?
{"intent": "evidence", "groups": [{"name": "A", "concept": "statin", "terms": ["atorvastatin", "Lipitor", "rosuvastatin", "Crestor", "simvastatin", "pravastatin", "statin"]}], "target": "A", "question": "statin stopped, switched, dose changed, side effects, reasons"}
Q: What conditions are in the dataset?
{"intent": "catalog", "groups": []}
Q: (after an answer about a group) what other drugs are these patients using?
{"intent": "profile", "groups": [], "previous": true, "target": "P"}
Q: (after an answer about a group) why did they stop metformin?
{"intent": "evidence", "groups": [], "previous": true, "target": "P", "question": "metformin stopped, reasons, side effects"}
Q: only women
{"intent": "search", "groups": []}

Question: """


def vocabulary(visits, n=100):
    """The most common coded diagnoses and medications, for grounding the planner's terms in what the data holds."""
    c = analysis.catalog(visits, top=n)
    return ", ".join(d["name"] for d in c["diagnoses"]), ", ".join(m["name"] for m in c["medications"])


def _int(x, lo, hi):
    return int(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and lo <= x <= hi else None


_NEG = re.compile(r"^(?:not|no|non|without|never|excluding|except)\b[\s-]*(?:on\s+|taking\s+|using\s+|any\s+)*", re.I)
# a follow-up about the previous answer's patients ("these patients", "they", "of them")
REFERS_BACK = re.compile(r"\b(these|those|this group|that group|same patients|of them|among them|the group|"
                         r"the cohort|the above)\b", re.I)
# weaker words ("they", "their") count only when the model named no new group: "what are they on?"
REFERS_BACK_WEAK = re.compile(r"\b(they|them|their|theirs)\b", re.I)


def _positive(text):
    """'not metformin' -> ('metformin', True): the negation belongs in a minus op, not in the group (else 'not not')."""
    t = str(text).strip()
    out = _NEG.sub("", t).strip()
    return (out, True) if out and out != t else (t, False)


def validate_plan(raw, message, has_previous=False):
    """A checked plan from the planner's JSON, or None. Filters the question doesn't state are dropped (small models
    invent age and year limits), names must refer to defined groups, at most 4 groups and 4 operations. A group the
    model wrote as "not X" becomes X (and an "and" with it a "minus"). A question that refers back ("these patients")
    to an earlier answer is about that answer's group, "P"."""
    if not isinstance(raw, dict) or raw.get("intent") not in INTENTS:
        return None
    msg = message.lower()
    previous = has_previous and (bool(raw.get("previous")) or bool(REFERS_BACK.search(msg)) or (
        not raw.get("groups") and bool(REFERS_BACK_WEAK.search(msg))))
    sex_ok = bool(re.search(r"\b(women|woman|female|females|men|man|male|males)\b", msg))
    nums = {int(n) for n in re.findall(r"\b\d{1,4}\b", msg)}
    groups, names = [], set()
    for g in (raw.get("groups") or [])[:4]:
        if not isinstance(g, dict) or not str(g.get("concept") or "").strip():
            continue
        name = str(g.get("name") or f"G{len(groups) + 1}")[:8]
        if name == "P":
            continue  # "P" is the previous answer, not a new group
        concept, negated = _positive(g["concept"])
        terms = [_positive(t)[0][:60] for t in (g.get("terms") or []) if isinstance(t, (str, int)) and str(t).strip()][:20]
        f = {k: _int(g.get(k), lo, hi) for k, lo, hi in (("age_min", 0, 120), ("age_max", 0, 120),
                                                          ("year_from", 1990, 2100), ("year_to", 1990, 2100))}
        f = {k: v for k, v in f.items() if v is not None and v in nums}  # only limits the question states
        sex = g.get("sex") if g.get("sex") in ("F", "M") and sex_ok else None
        groups.append({"name": name, "concept": concept[:80], "terms": [t for t in terms if t], "sex": sex,
                       "filters": f, "within_previous": bool(g.get("within_previous")) and has_previous, "negated": negated})
        names.add(name)
    if previous:
        names.add("P")
    negated = {g["name"] for g in groups if g["negated"]}
    ops = []
    for o in (raw.get("ops") or [])[:4]:
        if isinstance(o, dict) and o.get("op") in ("and", "or", "minus") and o.get("left") in names and o.get("right") in names:
            res = str(o.get("result") or f"R{len(ops) + 1}")[:8]
            op = "minus" if o["op"] == "and" and o["right"] in negated else o["op"]
            ops.append({"result": res, "op": op, "left": o["left"], "right": o["right"]})
            names.add(res)
    visits = [str(v).upper() for v in (raw.get("visits") or []) if re.fullmatch(r"V\d+", str(v).upper())][:10]
    intent = raw["intent"]
    if previous and intent == "search":
        intent = "profile"  # "what other drugs are these patients using?": about the whole previous group
    if previous and intent != "compare" and "P" not in {o["left"] for o in ops} | {o["right"] for o in ops}:
        for g in groups:  # "which of them also have ...": new groups are limited to the previous answer
            g["within_previous"] = True
    if intent in ("list", "count", "profile", "evidence", "compare") and not groups and not visits and not previous:
        return None
    target = raw.get("target") if raw.get("target") in names else (
        ops[-1]["result"] if ops else (groups[-1]["name"] if groups else ("P" if previous else None)))
    compare = [c for c in (raw.get("compare") or []) if c in names][:2]
    if intent == "compare" and len(compare) < 2:
        pool = [g["name"] for g in groups] + [o["result"] for o in ops]
        compare = (pool[:1] + pool[-1:]) if len(pool) >= 2 else []
        if len(compare) < 2:
            return None
    return {"intent": intent, "groups": groups, "ops": ops, "target": target, "compare": compare, "visits": visits,
            "question": str(raw.get("question") or message)[:200], "previous": previous}


def llm_plan(model, message, history, vocab, has_previous=False, config=None):
    """Ask the model for a plan (one JSON object); one repair attempt if it isn't valid. None if it can't."""
    dx, meds = vocab
    hints = knowledge.abbreviation_hints(message)
    abbrev = ("\nPossible meanings of the abbreviations in the question (a public medical abbreviation inventory, most "
              "common first). Pick the meaning that fits the question and put both the abbreviation and that meaning "
              "in the terms:\n" + hints) if hints else ""
    prompt = (PLANNER.replace("{dx}", dx[:2500]).replace("{meds}", meds[:2000]).replace("{history}", history or "none")
              .replace("{abbrev}", abbrev))
    msgs = [{"role": "user", "content": prompt + message}]
    for attempt in range(2):
        try:
            out = model.invoke(msgs, config=config or None)
            text = out.content if isinstance(out.content, str) else "".join(
                b.get("text", "") for b in out.content if isinstance(b, dict))
            raw = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        except Exception:  # noqa: BLE001
            raw, text = None, locals().get("text", "")
        plan = validate_plan(raw, message, has_previous)
        if plan:
            return plan
        msgs += [{"role": "assistant", "content": str(text)[:1500]},
                 {"role": "user", "content": "That was not a valid plan. Reply with ONE JSON object following the schema."}]
    return None


def from_rules(p):
    """The fallback planner's output (parse_plan, used only if the model's plan is unusable) in the plan format."""
    if not p:
        return None
    g = lambda name, concept, sex=None: {"name": name, "concept": concept, "terms": [], "sex": sex,  # noqa: E731
                                         "filters": {}, "within_previous": False}
    k, a, b = p["kind"], p["a"], p.get("b")
    plan = {"groups": [g("A", a)], "ops": [], "target": "A", "compare": [], "visits": [], "question": p.get("question") or a}
    if k == "sexes":
        return {**plan, "intent": "compare", "groups": [g("A", a, "F"), g("B", a, "M")], "compare": ["A", "B"]}
    if k in ("profile", "evidence"):
        return {**plan, "intent": k}
    plan["groups"].append(g("B", b))
    if k == "compare":
        return {**plan, "intent": "compare", "compare": ["A", "B"]}
    if k == "compare_rest":
        return {**plan, "intent": "compare", "ops": [{"result": "C", "op": "minus", "left": "B", "right": "A"}], "compare": ["A", "C"]}
    op = "minus" if k == "exclude" else "and"
    return {**plan, "intent": "list", "ops": [{"result": "C", "op": op, "left": "A", "right": "B"}], "target": "C"}


def run(kit, plan, previous_ids=None):
    """Execute a checked plan. Returns (focus group ID or None, results for the page and summary, headline)."""
    if plan["intent"] == "catalog":
        cat = analysis.catalog(kit.visits)
        return None, [{"kind": "catalog", "catalog": cat}], (f"The dataset has {cat['visits']} visits from {cat['patients']} "
                                                            f"patients, {len(cat['diagnoses'])} distinct coded diagnoses.")
    names, heads = {}, []
    if plan.get("previous") and previous_ids:
        label = next((g["label"] for k, g in kit.sets.items() if not k.startswith("_") and g["ids"] == list(previous_ids)[:kit.max]),
                     "the previous answer")
        names["P"] = kit._new(previous_ids, f"the previous answer ({label})"[:160])
        f = plan.get("previous_filters")
        if f is not None:  # a filter follow-up ("only women", "over 60") on the previous group
            from core.agent import _empty_filters
            full = {**_empty_filters(), **f}
            ids = [i for i in previous_ids if i in kit.visits and kit._passes(kit.visits[i], full)]
            words = {"F": "women", "M": "men"}.get(f.get("sex"), "")
            for k, v in f.items():
                if k != "sex":
                    words += f", {k.replace('_', ' ')} {v}"
            kit.sets[names["P"]]["ids"] = ids
            kit.sets[names["P"]]["label"] = f"{label}: {words.strip(', ') or 'no filters'}"[:160]
        heads.append(f"[{names['P']}] {len(kit.sets[names['P']]['ids'])} visits: {kit.sets[names['P']]['label']}")
    if plan["visits"]:
        ids = [v for v in plan["visits"] if v in kit.visits]
        names["_visits"] = kit._new(ids, "visits " + ", ".join(ids))
    for g in plan["groups"]:
        within = previous_ids if g["within_previous"] and previous_ids else None
        terms, added = knowledge.expand_drug_terms(g["concept"], g["terms"])
        if added:
            g["knowledge_terms"] = added[:40]  # shown under Details: what the vocabularies added to the model's terms
        sid = kit.group(clean_concept(g["concept"]) or g["concept"], g["sex"], terms, g["filters"], within)
        names[g["name"]] = sid
        heads.append(f"[{sid}] {len(kit.sets[sid]['ids'])} visits: {kit.sets[sid]['label']}")
    for o in plan["ops"]:
        sid = kit.combine(names[o["left"]], names[o["right"]], o["op"])
        names[o["result"]] = sid
        heads.append(f"[{sid}] {len(kit.sets[sid]['ids'])} visits: {kit.sets[sid]['label']}")
    focus = names.get(plan["target"]) or names.get("_visits") or next(iter(names.values()), None)
    if focus is None:
        return None, [], "No groups."
    intent = plan["intent"]
    if intent == "compare":
        out = [kit.compare(names[plan["compare"][0]], names[plan["compare"][1]])]
    elif intent == "evidence":
        concept = next((g["concept"] for g in plan["groups"] if names[g["name"]] == focus), plan["question"])
        terms = next((g["terms"] for g in plan["groups"] if names[g["name"]] == focus), [])
        out = [kit.evidence(focus, clean_concept(concept) or concept, plan["question"], terms), kit.profile(focus)]
    else:
        out = [kit.profile(focus)]
    return focus, out, "\n".join(heads)
