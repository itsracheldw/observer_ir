"""Clinical language handling: synonym/abbreviation expansion and mention context.

Two problems from the Milestone 2 error analysis drive this module:
  1. Vocabulary mismatch: "HTN" vs "hypertension", "high cholesterol" vs "hyperlipidemia", "statin" vs "atorvastatin".
  2. Context: "denies chest pain", "mother with HTN" and "HTN, resolved" contain the right words but the wrong meaning.

expand_query() adds synonyms to the query. classify_mentions() labels every mention of the query's concept in a
visit as affirmed, negated, family history, or historical, using short cue lists (a NegEx-style heuristic).
"""
import re

# Each group is one concept. Matching is on lowercase word boundaries. Terms that appear in boilerplate on almost every
# note (vitals "BP", lab "A1c", "Wt", "sleep") are left out on purpose: they would match every visit.
SYNONYMS = [
    ["hypertension", "htn", "high blood pressure", "elevated blood pressure"],
    ["diabetes", "dm", "dm2", "t2dm", "niddm", "iddm", "diabetic", "type 2 diabetes"],
    ["prediabetes", "pre-diabetes", "pre-dm", "prediabetic", "elevated a1c", "elevated hemoglobin a1c"],
    ["gestational diabetes", "gdm"],
    ["hyperlipidemia", "hld", "high cholesterol", "hypercholesterolemia", "dyslipidemia", "cholesterol", "ldl", "hypertriglyceridemia"],
    ["statin", "atorvastatin", "rosuvastatin", "simvastatin", "pravastatin", "lovastatin"],
    ["insulin", "lantus", "glargine", "lispro", "aspart", "humalog", "novolog", "basaglar", "tresiba", "levemir", "iddm"],
    ["metformin", "glucophage"],
    ["chest pain", "cp", "chest pressure", "chest discomfort", "angina"],
    ["shortness of breath", "sob", "dyspnea", "winded", "doe", "short of breath"],
    ["atrial fibrillation", "afib", "a-fib", "af", "atrial flutter", "aflutter"],
    ["gerd", "reflux", "gastroesophageal reflux", "heartburn"],
    ["colonoscopy", "colon cancer screening", "colorectal cancer screening", "colorectal screening"],
    ["follow-up", "f/u", "follow up"],
    ["coronary artery disease", "cad", "myocardial infarction", "mi", "atherosclerosis"],
    ["depression", "depressed", "low mood", "phq-9", "phq-2", "phq", "anhedonia", "major depressive"],
    ["obesity", "obese", "bmi"],
    ["low back pain", "lbp", "back pain", "lumbar"],
    ["knee pain", "knee", "osteoarthritis", "oa"],
    ["insomnia", "trouble sleeping", "can't sleep", "trouble falling asleep"],
    ["fatigue", "tired", "exhausted", "fatigued"],
    ["sarcoidosis", "sarcoid"],
    ["raynaud's", "raynaud", "raynauds"],
    ["myeloma", "smoldering myeloma", "multiple myeloma", "m-spike"],
    ["side effect", "adverse effect", "cough", "myalgia", "diarrhea", "intolerance"],
    ["weight loss", "lose weight", "losing weight"],
]
NEGATION = r"\b(no|not|denies|denied|deny|negative for|without|no hx of|no history of|no personal hx of|free of|ruled out|r/o)\b"
FAMILY = r"\b(mother|father|sister|brother|son|daughter|maternal|paternal|grandmother|grandfather|aunt|uncle|family history|fh|relation)\b"
HISTORY = r"\b(resolved|history of|hx of|h/o|previously|prior|in remission|no longer|stopped|off meds|childhood)\b"
INTENT = {
    "negated": r"\b(denied|denies|deny|no history of|no hx|negative|without|ruled out|not)\b",
    "family": r"\b(family|mother|father|sister|brother|fh|relative)\b",
    "historical": r"\b(resolved|history of|previous|past|prior|used to)\b",
}
STOP = set("patients patient visits visit with who what which the a an of for to in on and or that was were have has had is are been "
           "my dad's mom's dad mom doctor say said about any anyone did does talked talk all time currently since despite their "
           "may be taking started given find show me list mentioning mention mentions mentioned treated treatment treating "
           "disease diseases condition conditions diagnosed diagnosis".split())


def _pattern(term):
    return re.compile(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])")


GROUP_PATTERNS = [[_pattern(t) for t in g] for g in SYNONYMS]


def query_concepts(query):
    """Synonym groups the query mentions, plus leftover content words that match no group."""
    q = query.lower()
    groups = [i for i, pats in enumerate(GROUP_PATTERNS) if any(p.search(q) for p in pats)]
    covered = {w for i in groups for t in SYNONYMS[i] for w in t.split()}
    words = [w for w in re.findall(r"[a-z0-9'/-]+", q) if w not in STOP and w not in covered and len(w) > 2]
    return groups, words


# Keyword rankers score words, not phrases: adding "high blood pressure" adds "blood" and "pressure", which appear in
# the vitals line of nearly every note. Synonyms containing these boilerplate words are left out of the expanded query
# (they are still used, as whole phrases, when classifying mention context).
BOILERPLATE_WORDS = {"blood", "pressure", "bp", "bmi", "a1c", "hemoglobin", "elevated", "weight", "high", "pain"}


def expand_query(query):
    """Append the synonyms of every concept the query mentions, skipping ones built from boilerplate words."""
    groups, _ = query_concepts(query)
    q = query.lower()
    extra = [t for i in groups for t in SYNONYMS[i]
             if t not in q and not (set(t.split()) & BOILERPLATE_WORDS)]
    return query if not extra else query + " " + " ".join(extra)


def query_intent(query):
    q = query.lower()
    return {name for name, pat in INTENT.items() if re.search(pat, q)}


def _segments(text):
    """Split note text into short clauses: bullets, sentences, table cells and line breaks."""
    return [s for s in re.split(r"\s{2,}-\s|\s-\s|[.;\n]|\s{3,}|\|", text.lower()) if s.strip()]


def find_mention(seg, groups, words):
    """Match object for the query's concept in one clause, or None. Known concepts match any synonym;
    unknown ones (no synonym group) need every content word in the same clause, so a lone "disease" doesn't count."""
    if groups:
        return next((m for i in groups for p in GROUP_PATTERNS[i] if (m := p.search(seg))), None)
    if not words:
        return None
    found = [_pattern(w).search(seg) for w in words]
    return found[0] if all(found) else None


def classify_mentions(visit, query):
    """Count how the query's concepts are mentioned in a visit: affirmed, negated, family, historical."""
    groups, words = query_concepts(query)
    counts = {"affirmed": 0, "negated": 0, "family": 0, "historical": 0}
    for seg in _segments(visit["diagnosis"] + " ; " + visit["text"]):
        m = find_mention(seg, groups, words)
        if not m:
            continue
        before = seg[: m.start()][-60:]
        if re.search(FAMILY, seg):
            counts["family"] += 1
        elif re.search(NEGATION, before):
            counts["negated"] += 1
        elif re.search(HISTORY, seg):
            counts["historical"] += 1
        else:
            counts["affirmed"] += 1
    return counts


def context_factor(counts, intent):
    """Score multiplier for one visit. Visits whose only mentions contradict the query's intent are pushed down."""
    total = sum(counts.values())
    if total == 0:
        return 1.0
    if "negated" in intent:
        return 1.5 if counts["negated"] else 0.5
    if "family" in intent:
        return 1.5 if counts["family"] else 0.6
    if "historical" in intent:
        return 1.4 if counts["historical"] else 0.7
    if counts["affirmed"] == 0:
        return 0.3  # e.g. only "denies chest pain" or "mother with HTN" for a query about the patient's own condition
    return 1.0
