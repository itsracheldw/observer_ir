"""Download the public medical vocabularies that core/knowledge.py reads, into data/vocab/ (or OBSERVER_VOCAB_DIR).

    python scripts/update_vocab.py                 # everything (about 5 minutes; needs internet)
    python scripts/update_vocab.py --only abbrev   # or: --only rxnorm
    python scripts/update_vocab.py --abbrev-file Metainventory_Version1.0.0.csv   # an already downloaded copy

Sources (all public, no account or key):
- NLM RxClass API: every FDA Established Pharmacologic Class (EPC) and its ingredients.
- NLM RxNorm API: the brand names of each of those ingredients.
- Medical Abbreviation and Acronym Meta-Inventory (Grossman Liu et al., 2021), GitHub: abbreviations and their senses.

Only public class IDs and RxNorm concept IDs are sent to NLM, never anything from the visits. The files are not
committed (the inventory's sources carry their own terms); rerun this to refresh them, e.g. monthly. In Colab, point
OBSERVER_VOCAB_DIR at a folder on the Penn Drive so a new runtime doesn't download again.
"""
import argparse
import csv
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import knowledge  # noqa: E402

RXNAV = "https://rxnav.nlm.nih.gov/REST"
META_URL = ("https://raw.githubusercontent.com/lisavirginia/clinical-abbreviations/master/metainventory/"
            "Metainventory_Version1.0.0.csv")
csv.field_size_limit(10_000_000)


def fetch(url, tries=4, timeout=60):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "observer-ir-vocab/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - network hiccup: back off and retry
            if i == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(2 ** i)


def get_json(path, **params):
    time.sleep(0.06)  # NLM asks for at most 20 requests per second
    return json.loads(fetch(f"{RXNAV}/{path}?{urllib.parse.urlencode(params)}"))


def epc_classes():
    """[(class ID, class name)] for every FDA Established Pharmacologic Class."""
    data = get_json("rxclass/allClasses.json", classTypes="EPC")
    rows = (data.get("rxclassMinConceptList") or {}).get("rxclassMinConcept") or []
    return [(r["classId"], r["className"]) for r in rows if r.get("classId") and r.get("className")]


def class_members(class_id):
    """[(rxcui, ingredient name)] of a class (FDA labels; DailyMed if the labels give none)."""
    for source in ("FDASPL", "DAILYMED"):
        try:
            data = get_json("rxclass/classMembers.json", classId=class_id, relaSource=source, rela="has_EPC")
        except RuntimeError:
            continue
        rows = (data.get("drugMemberGroup") or {}).get("drugMember") or []
        out = [(m["minConcept"]["rxcui"], m["minConcept"]["name"].lower()) for m in rows
               if (m.get("minConcept") or {}).get("tty") in ("IN", "PIN", "MIN")]
        if out:
            return out
    return []


def brand_names(rxcui):
    try:
        data = get_json(f"rxcui/{rxcui}/related.json", tty="BN")
    except RuntimeError:
        return []
    groups = (data.get("relatedGroup") or {}).get("conceptGroup") or []
    return sorted({p["name"] for g in groups for p in (g.get("conceptProperties") or []) if p.get("name")})


def pull_rxnorm(out_dir, workers=6):
    classes = epc_classes()
    print(f"RxClass: {len(classes)} EPC classes; fetching members ...", flush=True)
    members, ingredients = {}, {}
    with ThreadPoolExecutor(workers) as pool:
        for (cid, name), rows in zip(classes, pool.map(lambda c: class_members(c[0]), classes)):
            if rows:
                members[name] = sorted({n for _, n in rows})
                ingredients.update({n: r for r, n in rows})
    print(f"  {len(members)} classes with members, {len(ingredients)} ingredients; fetching brand names ...", flush=True)
    names = sorted(ingredients)
    brands = {}
    with ThreadPoolExecutor(workers) as pool:
        for n, bns in zip(names, pool.map(lambda n: brand_names(ingredients[n]), names)):
            bns = [b for b in bns if b.lower() != n]
            if bns:
                brands[n] = bns
    (out_dir / "drug_classes.json").write_text(json.dumps(members, indent=0, sort_keys=True), encoding="utf-8")
    (out_dir / "brands.json").write_text(json.dumps(brands, indent=0, sort_keys=True), encoding="utf-8")
    print(f"  wrote drug_classes.json ({len(members)}) and brands.json ({len(brands)})")
    return {"classes": len(members), "ingredients": len(ingredients), "brands": len(brands)}


def build_abbreviations(text, senses=5):
    """{SHORT FORM: [most common senses]}: each sense counted once per source row, ranked by how many rows (from how
    many inventories) give it."""
    count, shown = defaultdict(Counter), defaultdict(Counter)
    for r in csv.DictReader(io.StringIO(text), delimiter="|"):
        sf = (r.get("SF") or "").strip()
        lf = (r.get("LF") or "").strip()
        key = (r.get("NormLF") or lf).strip().lower()
        if not (1 < len(sf) <= 10) or not lf or len(lf) > 60:
            continue
        count[sf.upper()][key] += 1
        shown[(sf.upper(), key)][lf.lower()] += 1
    return {sf: [shown[(sf, k)].most_common(1)[0][0] for k, _ in c.most_common(senses)] for sf, c in count.items()}


def pull_abbreviations(out_dir, path=None):
    text = Path(path).read_text(encoding="utf-8") if path else fetch(META_URL, timeout=300).decode("utf-8")
    ab = build_abbreviations(text)
    (out_dir / "abbreviations.json").write_text(json.dumps(ab, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    print(f"Meta-inventory: wrote abbreviations.json ({len(ab)} short forms)")
    return {"abbreviations": len(ab)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", choices=["rxnorm", "abbrev"])
    ap.add_argument("--abbrev-file", help="a downloaded copy of the meta-inventory CSV")
    ap.add_argument("--out", help="folder (default OBSERVER_VOCAB_DIR or data/vocab)")
    args = ap.parse_args()
    out_dir = Path(args.out) if args.out else knowledge.vocab_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if args.only in (None, "abbrev"):
        meta["abbreviations"] = pull_abbreviations(out_dir, args.abbrev_file)
    if args.only in (None, "rxnorm"):
        meta["rxnorm"] = pull_rxnorm(out_dir)
    meta["pulled"] = time.strftime("%Y-%m-%d")
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    knowledge.reset()
    print("knowledge:", knowledge.status())


if __name__ == "__main__":
    main()
