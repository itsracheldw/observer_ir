"""S2's published vocabularies (masterplan 3.2): RxNorm/RxClass, the medical abbreviation meta-inventory
(Grossman Liu et al., 2021) and HPO exact + layperson synonyms. Files are built by scripts/update_vocab.py into
data/vocab/. Query phrases are matched longest first; original terms weigh 1.0, expansions 0.5, an abbreviation
with n senses or an HPO term with n synonyms adds each at 0.5 / n, and a term reached through several
vocabularies is added once at its highest weight."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from observer_eval.infra.guards import InputError

# Ordinary question words that are never read as abbreviations (masterplan 3.2). Drafted from the query file only
# (no labels, no model output); see docs/ASSUMPTIONS.md.
ORDINARY_WORDS = frozenset("""
patient patients visit visits doctor doctors provider providers said says say told tell asked ask reported reporting
report describe described describing find which whose who mentioned mention talked talk discussed discussing explain
explained care test tests result results shot shots pill pills medicine medicines medication medications new recent
recently last time times day days week weeks month months year years ago since before after every daily night nights
morning home back way even like also still already never ever really just much many more less bad better good fine
sure help get got getting take taking took start started stop stopped quit use using used men women man woman age
old older young someone something nothing things thing end same gender high low plan change changes changed option
options pick food drink store done made make keep kept feel feels feeling came come went go going well right left
word words part parts may can might could would should will lot lots part least most first one two ten
""".split())


@dataclass(frozen=True)
class Expansion:
    phrase: str        # the term to search for (words, unstemmed)
    weight: float
    source: str        # rxnorm | rxclass | abbreviation | hpo | phrase


def _norm(phrase: str) -> tuple:
    return tuple(re.findall(r"[a-z0-9_]+", str(phrase).lower()))


class Knowledge:
    def __init__(self, vocab_dir, cfg, stopwords=frozenset()):
        vocab_dir = Path(vocab_dir)
        files = {n: vocab_dir / f"{n}.json" for n in ("rxnorm", "abbreviations", "hpo")}
        missing = [str(p.name) for p in files.values() if not p.exists()]
        if missing:
            raise InputError(f"vocabulary files missing in {vocab_dir}: {missing} (run `make vocab`)")
        self.cfg = cfg
        self.stop = stopwords
        w = cfg.expansion.expansion_weight
        self.index: dict[tuple, dict[str, tuple[float, str]]] = {}
        self.abbrev_only: set[tuple] = set()
        rx = json.loads(files["rxnorm"].read_text(encoding="utf-8"))
        for group in rx.get("synonym_groups", []):
            names = {_norm(n) for n in group if _norm(n)}
            for a in names:
                for b in names - {a}:
                    self._add(a, b, w, "rxnorm")
        for cls, members in rx.get("classes", {}).items():
            a = _norm(cls)
            for m in members:
                if _norm(m) and _norm(m) != a:
                    self._add(a, _norm(m), w, "rxclass")
        ab = json.loads(files["abbreviations"].read_text(encoding="utf-8")).get("abbreviations", {})
        reverse: dict[tuple, set] = {}
        for sf, lfs in ab.items():
            s = _norm(sf)
            senses = {_norm(lf) for lf in lfs if _norm(lf) and _norm(lf) != s}
            for lf in senses:
                self._add(s, lf, w / len(senses), "abbreviation")
                reverse.setdefault(lf, set()).add(s)
        for lf, sfs in reverse.items():
            for s in sfs:
                self._add(lf, s, w / len(sfs), "abbreviation")
        self.abbrev_only = {k for k, v in self.index.items() if all(src == "abbreviation" for _, src in v.values())}
        hp = json.loads(files["hpo"].read_text(encoding="utf-8"))
        for group in hp.get("groups", []):
            names = {_norm(n) for n in group if _norm(n)}
            for a in names:
                others = names - {a}
                for b in others:
                    self._add(a, b, w / len(others), "hpo")
        self.max_words = int(cfg.expansion.max_phrase_words)

    def _add(self, key: tuple, target: tuple, weight: float, source: str):
        d = self.index.setdefault(key, {})
        t = " ".join(target)
        if t not in d or d[t][0] < weight:
            d[t] = (weight, source)

    def _allowed(self, words: tuple) -> bool:
        if words not in self.index:
            return False
        if len(words) == 1 and words in self.abbrev_only:
            w = words[0]
            return (len(w) >= self.cfg.expansion.min_abbreviation_chars and w not in self.stop
                    and w not in ORDINARY_WORDS)
        if len(words) == 1 and words[0] in self.stop:
            return False
        return True

    def expand(self, words: list[str]) -> list[Expansion]:
        """Longest-first matches over the query's words -> expansion terms (and multi-word matched phrases)."""
        found: dict[str, tuple[float, str]] = {}
        i, n = 0, len(words)
        while i < n:
            hit = None
            for L in range(min(self.max_words, n - i), 0, -1):
                key = tuple(words[i:i + L])
                if self._allowed(key):
                    hit = key
                    break
            if hit is None:
                i += 1
                continue
            entries = dict(self.index[hit])
            if len(hit) == 1 and words[i] in ORDINARY_WORDS:
                entries = {t: v for t, v in entries.items() if v[1] != "abbreviation"}
            if len(hit) > 1:
                found[" ".join(hit)] = (max(found.get(" ".join(hit), (0, ""))[0], 1.0), "phrase")
            for t, (wt, src) in entries.items():
                if t not in found or found[t][0] < wt:
                    found[t] = (wt, src)
            i += len(hit)
        return [Expansion(t, wt, src) for t, (wt, src) in sorted(found.items())]
