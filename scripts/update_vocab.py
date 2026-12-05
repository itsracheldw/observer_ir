"""Fetch S2's published vocabularies into data/vocab/ (masterplan 3.2), with VERSIONS.json (source, URL, date,
SHA-256 of what was downloaded), and NLTK's English stopwords. Needs internet; run on the Mac if the cluster has
none, then commit data/vocab/*.json.

    python scripts/update_vocab.py

Only entries that a query phrase can reach are kept (S2 only ever looks up the query's own words), so the files
stay small; the full downloads are not committed. See docs/ASSUMPTIONS.md.
  - RxNorm / RxClass: RxNav REST APIs (NLM). For each query phrase that is an exact RxNorm ingredient or brand name,
    its ingredient and brand names; for each phrase that is an RxClass class name, the class's member ingredients.
  - Medical abbreviation meta-inventory (Grossman Liu et al., 2021): its public release file.
  - HPO (Kohler et al., 2021): hp.json; exact synonyms and layperson synonyms only, no parents or children.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import _boot  # noqa: F401

from observer_eval.config import load_config
from observer_eval.io.queries import load_queries, load_red_team

RXNAV = "https://rxnav.nlm.nih.gov/REST"
META_URLS = [
    "https://raw.githubusercontent.com/lisavirginia/clinical-abbreviations/master/metainventory/Metainventory_Version1.0.0.csv",
]
HPO_URL = "https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/hp.json"
LAY = "layperson"


def get(url: str, retries: int = 4, timeout: int = 60) -> bytes:
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "observer-eval-vocab/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 ** k)
    raise RuntimeError(f"download failed after {retries} tries: {url} ({type(last).__name__})")


def norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9_]+", str(s).lower()))


def query_ngrams(cfg, max_n=6) -> set[str]:
    texts = [q.text for q in load_queries(cfg)]
    try:
        texts += [q.text for q in load_red_team(cfg)]
    except Exception:  # noqa: BLE001 - the red-team file is optional here
        pass
    out = set()
    for t in texts:
        w = re.findall(r"[a-z0-9_]+", t.lower())
        for n in range(1, max_n + 1):
            out |= {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
    return out


# ---------------------------------------------------------------- parsers (unit-tested offline)


def parse_metainventory(raw: bytes, keep: set[str]) -> dict:
    text = raw.decode("utf-8", errors="ignore")
    first = text.splitlines()[0] if text else ""
    delim = "|" if first.count("|") > first.count(",") else ","
    rows = csv.DictReader(io.StringIO(text), delimiter=delim)
    cols = {c.lower(): c for c in rows.fieldnames or []}
    sf_c = cols.get("sf") or cols.get("normsf")
    lf_c = cols.get("lf") or cols.get("normlf")
    if not sf_c or not lf_c:
        raise RuntimeError(f"meta-inventory: SF/LF columns not found in {list(cols)}")
    out: dict[str, set] = {}
    for r in rows:
        sf, lf = norm(r[sf_c]), norm(r[lf_c])
        if sf and lf and sf != lf and (sf in keep or lf in keep):
            out.setdefault(sf, set()).add(lf)
    return {k: sorted(v) for k, v in sorted(out.items())}


def parse_hpo(raw: bytes, keep: set[str]) -> tuple[list, str]:
    data = json.loads(raw)
    graph = data["graphs"][0]
    version = (graph.get("meta") or {}).get("version", "unknown")
    groups = []
    for node in graph.get("nodes", []):
        label = node.get("lbl")
        if not label or not str(node.get("id", "")).startswith("http://purl.obolibrary.org/obo/HP_"):
            continue
        names = {norm(label)}
        for syn in (node.get("meta") or {}).get("synonyms", []) or []:
            pred, stype = syn.get("pred", ""), str(syn.get("synonymType", ""))
            if pred == "hasExactSynonym" or stype.endswith(LAY):
                names.add(norm(syn.get("val", "")))
        names.discard("")
        if len(names) > 1 and names & keep:
            groups.append(sorted(names))
    return groups, version


def rx_group(term: str) -> list[str]:
    """Ingredient and brand names related to an exact RxNorm name (empty if none)."""
    d = json.loads(get(f"{RXNAV}/rxcui.json?name={urllib.parse.quote(term)}&search=0"))
    ids = (d.get("idGroup") or {}).get("rxnormId") or []
    names = set()
    for rxcui in ids[:3]:
        rel = json.loads(get(f"{RXNAV}/rxcui/{rxcui}/related.json?tty=IN+BN"))
        for g in (rel.get("relatedGroup") or {}).get("conceptGroup", []) or []:
            for c in g.get("conceptProperties", []) or []:
                names.add(norm(c.get("name", "")))
    names.discard("")
    return sorted(names | {norm(term)}) if len(names) >= 1 else []


def rx_class(term: str) -> list[str]:
    d = json.loads(get(f"{RXNAV}/rxclass/class/byName.json?className={urllib.parse.quote(term)}"))
    members = set()
    for c in ((d.get("rxclassMinConceptList") or {}).get("rxclassMinConcept") or [])[:3]:
        src = {"EPC": "DAILYMED", "MOA": "DAILYMED", "PE": "DAILYMED"}.get(c.get("classType"), "ATC")
        m = json.loads(get(f"{RXNAV}/rxclass/classMembers.json?classId={urllib.parse.quote(c['classId'])}"
                           f"&relaSource={src}"))
        for x in (m.get("drugMemberGroup") or {}).get("drugMember", []) or []:
            members.add(norm((x.get("minConcept") or {}).get("name", "")))
    members.discard("")
    return sorted(members)


def main() -> int:
    cfg = load_config()
    vdir = Path(cfg.paths.vocab_dir)
    vdir.mkdir(parents=True, exist_ok=True)
    keep = query_ngrams(cfg)
    words = {k for k in keep if len(k) > 2}
    versions = {"retrieved": date.today().isoformat(), "query_ngrams": len(keep)}
    import nltk
    nltk.download("stopwords", download_dir=str(cfg.paths.nltk_data), quiet=True)
    from nltk.corpus import stopwords
    nltk.data.path.insert(0, str(cfg.paths.nltk_data))
    (vdir / "stopwords_english.txt").write_text("\n".join(sorted(stopwords.words("english"))) + "\n")
    versions["nltk_stopwords"] = {"nltk": nltk.__version__, "file": "stopwords_english.txt"}

    raw = None
    for url in META_URLS:
        try:
            raw = get(url)
            versions["abbreviations"] = {"url": url, "sha256": hashlib.sha256(raw).hexdigest()}
            break
        except RuntimeError as e:
            print(e)
    if raw is None:
        print("abbreviation meta-inventory could not be downloaded; set META_URLS in this script")
        return 1
    ab = parse_metainventory(raw, keep)
    (vdir / "abbreviations.json").write_text(json.dumps({"abbreviations": ab}, indent=1))
    print(f"abbreviations: {len(ab)} short forms kept")

    raw = get(HPO_URL, timeout=300)
    groups, version = parse_hpo(raw, keep)
    versions["hpo"] = {"url": HPO_URL, "version": version, "sha256": hashlib.sha256(raw).hexdigest()}
    (vdir / "hpo.json").write_text(json.dumps({"groups": groups}, indent=1))
    print(f"hpo: {len(groups)} synonym groups kept")

    # RxNorm / RxClass: download the full name lists once and match query phrases locally, then look up only the
    # phrases that are real names (about 13,000 query phrases would otherwise mean hours of one-by-one requests)
    # seeds are ingredient names only (IN, PIN, MIN): brand names that are everyday words ("today", "dragon")
    # would otherwise expand ordinary queries; a brand still matches through its ingredient's name group
    allc = json.loads(get(f"{RXNAV}/allconcepts.json?tty=IN+PIN+MIN", timeout=180))
    names = {norm(c.get("name", "")) for c in (allc.get("minConceptGroup") or {}).get("minConcept", []) or []}
    cls = json.loads(get(f"{RXNAV}/rxclass/allClasses.json?classTypes=EPC+ATC1-4+MOA", timeout=120))
    class_names = {norm(c.get("className", "")) for c in
                   (cls.get("rxclassMinConceptList") or {}).get("rxclassMinConcept", []) or []}
    drug_hits = sorted(w for w in words if w in names)
    class_hits = sorted(w for w in words if w in class_names)
    print(f"rxnav: {len(names)} ingredient names, {len(class_names)} class names; query phrases matching: "
          f"{len(drug_hits)} drugs, {len(class_hits)} classes")
    syn, classes = [], {}
    for term in drug_hits:
        time.sleep(0.06)                     # RxNav asks for at most 20 requests a second
        try:
            g = rx_group(term)
            if len(g) > 1:
                syn.append(g)
        except RuntimeError as e:
            print(f"   rxnav: {e}")
    for term in class_hits:
        time.sleep(0.06)
        try:
            members = rx_class(term)
            if members:
                classes[term] = members
        except RuntimeError as e:
            print(f"   rxnav: {e}")
    uniq = sorted({tuple(g) for g in syn})
    (vdir / "rxnorm.json").write_text(json.dumps({"synonym_groups": [list(g) for g in uniq], "classes": classes},
                                                 indent=1))
    versions["rxnorm"] = {"api": RXNAV, "groups": len(uniq), "classes": len(classes),
                          "matched_drug_phrases": drug_hits, "matched_class_phrases": class_hits}
    (vdir / "VERSIONS.json").write_text(json.dumps(versions, indent=1))
    print(f"rxnorm: {len(uniq)} name groups, {len(classes)} classes; versions in {vdir / 'VERSIONS.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
