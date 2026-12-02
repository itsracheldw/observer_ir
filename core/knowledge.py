"""Medical vocabularies pulled from public sources, so drug classes, brand names and abbreviations are not hand-written.

`scripts/update_vocab.py` downloads them into data/vocab/ (or OBSERVER_VOCAB_DIR); run it again to refresh:
- drug_classes.json   FDA Established Pharmacologic Classes (EPC) and their ingredients, from NLM RxClass
                      (e.g. "HMG-CoA Reductase Inhibitor" -> atorvastatin, rosuvastatin, ...)
- brands.json         ingredient -> brand names, from RxNorm (atorvastatin -> Lipitor)
- abbreviations.json  short form -> its most common senses, from the Medical Abbreviation and Acronym
                      Meta-Inventory (HTN -> hypertension, ...)
- meta.json           when each was pulled and how many entries

How they're used, with the model deciding:
- The planner gets the possible senses of the abbreviations in the question and picks the one that fits ("DM" in a
  diabetes question is diabetes mellitus, not dextromethorphan): the model contextualizes, the list only offers.
- Each group's terms (the model's own expansion) get the ingredients of a drug class the model named and the brand
  names of every ingredient among them.
Without the files (CI, a fresh machine) nothing is added and core/research.py's small built-in list is the fallback;
/health says which is in use. Nothing here is sent anywhere: the files are read locally.
"""
import json
import os
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# words that look like abbreviations but are ordinary English in a question
_COMMON = set("""a an and are as at be but by did do does for from had has have how i if in is it its many me more most
my no not of on only or over per she so than that the their them these they this those to under up us was we were what
when which who whom why with without you all any age ages year years men man women woman show list give find take
taking use used who's last first new old other others same also both each few less once one two three four five""".split())


def vocab_dir():
    return Path(os.getenv("OBSERVER_VOCAB_DIR") or ROOT / "data" / "vocab")


def _read(name):
    p = vocab_dir() / name
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=1)
def load():
    """{"classes": {class name: [ingredients]}, "brands": {ingredient: [brands]}, "abbrev": {SF: [senses]},
    "meta": {...}}; empty dicts for files that are missing."""
    return {"classes": _read("drug_classes.json"), "brands": _read("brands.json"),
            "abbrev": _read("abbreviations.json"), "meta": _read("meta.json")}


def reset():
    load.cache_clear()
    _class_index.cache_clear()


def status():
    k = load()
    parts = []
    if k["classes"]:
        parts.append(f"RxClass EPC {len(k['classes'])} classes")
    if k["brands"]:
        parts.append(f"RxNorm brands for {len(k['brands'])} ingredients")
    if k["abbrev"]:
        parts.append(f"abbreviation meta-inventory {len(k['abbrev'])} short forms")
    if not parts:
        return "built-in list only (run scripts/update_vocab.py)"
    pulled = k["meta"].get("pulled")
    return "; ".join(parts) + (f" (pulled {pulled})" if pulled else "")


def _norm(s):
    s = re.sub(r"\[.*?\]|\(.*?\)", " ", str(s).lower())
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return re.sub(r"(?<=[a-z]{3})s\b", "", s)  # "inhibitors" -> "inhibitor"


@lru_cache(maxsize=1)
def _class_index():
    return {_norm(name): (name, members) for name, members in load()["classes"].items()}


def class_members(term):
    """Ingredients of the FDA drug classes a term names: the exact class ("HMG-CoA reductase inhibitors"), or every
    class whose name holds all of the term's words ("GLP-1 agonist" -> "GLP-1 Receptor Agonist"; two words at least,
    so "inhibitor" alone names nothing)."""
    n = _norm(term)
    if len(n) < 5:
        return []
    idx = _class_index()
    if n in idx:
        return list(idx[n][1])
    words = set(n.split())
    if len(words) < 2:
        return []
    out = []
    for key, (_, members) in idx.items():
        if words <= set(key.split()):
            out += [m for m in members if m not in out]
    return out[:60]


def expand_drug_terms(concept, terms, limit=80):
    """The model's terms plus: the ingredients of any drug class named among them, and the brand names of every
    ingredient among them. Returns (terms, what was added) so the page can show it."""
    k = load()
    if not (k["classes"] or k["brands"]):
        return list(terms), []
    out = list(dict.fromkeys([t for t in terms if t]))
    have = {t.lower() for t in out}
    added = []
    def add(x):
        if x.lower() not in have:
            out.append(x)
            have.add(x.lower())
            added.append(x)
    for t in [concept] + list(terms):
        for m in class_members(t):
            add(m)
    for t in list(out):
        for b in k["brands"].get(t.lower(), [])[:6]:
            add(b)
    return out[:limit], added[: max(0, limit - len(terms))]


def abbreviation_hints(message, senses=5, limit=8):
    """'HTN: hypertension | hypertensive | ...' lines for the abbreviations in a question, for the planner to choose
    from. Only short forms in the inventory; ordinary English words are skipped."""
    ab = load()["abbrev"]
    if not ab:
        return ""
    lines, seen = [], set()
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9/\-]{1,9}", message):
        key = tok.upper()
        if key in seen or tok.lower() in _COMMON or key not in ab:
            continue
        if not (tok.isupper() or len(tok) <= 4):  # longer lowercase words are words, not abbreviations
            continue
        seen.add(key)
        lines.append(f"{key}: " + " | ".join(ab[key][:senses]))
        if len(lines) >= limit:
            break
    return "\n".join(lines)
