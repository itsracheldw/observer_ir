"""ConText (Harkema et al., 2009; medspaCy, Eyre et al., 2021) for S2: each matched mention is affirmed, negated,
historical, family or hypothetical (masterplan 3.2).

Sentences: notes use medspaCy's default splitter (PyRuSH); in line-based passages every line (a transcript row, a
'column: value' line) starts a new sentence, split further by the same splitter. A mention in a sentence ending
with '?' (a question in a transcript) is hypothetical. Tested on made-up sentences only.
"""
from __future__ import annotations

import logging

FLAGS = ("negated", "historical", "family", "hypothetical")
INTENT_FLAGS = ("negated", "historical", "family")
_CATEGORY = {"NEGATED_EXISTENCE": "negated", "HISTORICAL": "historical", "FAMILY": "family",
             "HYPOTHETICAL": "hypothetical", "POSSIBLE_EXISTENCE": None}


def _ensure_quickumls():
    """medspaCy imports `quickumls` at import time for its optional UMLS component, which this study never uses.
    Where that package can't be built (e.g. some Python 3.13 setups), register an empty stand-in so ConText still
    loads. The stand-in provides nothing; using the UMLS component would fail loudly."""
    try:
        import quickumls  # noqa: F401
    except ImportError:
        import sys
        import types
        mod = types.ModuleType("quickumls")
        mod.spacy_component = types.ModuleType("quickumls.spacy_component")
        sys.modules["quickumls"] = mod
        sys.modules["quickumls.spacy_component"] = mod.spacy_component


def _quiet():
    try:
        from loguru import logger
        logger.remove()
    except Exception:  # noqa: BLE001 - logging is optional
        pass
    logging.getLogger("PyRuSH").setLevel(logging.WARNING)


class ContextEngine:
    def __init__(self):
        _quiet()
        _ensure_quickumls()
        try:
            import medspacy
        except ImportError as e:
            raise RuntimeError("medspaCy is required for S2 (pip install -r requirements.lock)") from e
        self.nlp = medspacy.load(medspacy_enable=["medspacy_pyrush", "medspacy_context"])
        self.context = self.nlp.get_pipe("medspacy_context")
        self.pre = [self.nlp.get_pipe(n) for n in self.nlp.pipe_names if n != "medspacy_context"]

    def parse(self, text: str, line_based: bool):
        doc = self.nlp.make_doc(text)
        for p in self.pre:
            doc = p(doc)
        if line_based:
            for i, tok in enumerate(doc):
                if i > 0 and "\n" in doc[i - 1].text_with_ws:
                    tok.is_sent_start = True
        return doc

    def _flags_for(self, doc, spans):
        from spacy.util import filter_spans
        ents, keep = [], []
        for k, (a, b) in enumerate(spans):
            sp = doc.char_span(a, b, label="TARGET", alignment_mode="expand")
            if sp is not None:
                ents.append(sp)
                keep.append(k)
        out = [set() for _ in spans]
        remaining = list(zip(keep, ents))
        while remaining:
            chosen = filter_spans([e for _, e in remaining])
            chosen_ids = {(e.start, e.end) for e in chosen}
            batch = [(k, e) for k, e in remaining if (e.start, e.end) in chosen_ids]
            seen = set()
            batch = [(k, e) for k, e in batch if not ((e.start, e.end) in seen or seen.add((e.start, e.end)))]
            doc.ents = [e for _, e in batch]
            doc = self.context(doc)
            by_pos = {(e.start, e.end): e for e in doc.ents}
            for k, e in batch:
                ent = by_pos[(e.start, e.end)]
                fl = set()
                if ent._.is_negated:
                    fl.add("negated")
                if ent._.is_historical:
                    fl.add("historical")
                if ent._.is_family:
                    fl.add("family")
                if ent._.is_hypothetical:
                    fl.add("hypothetical")
                if ent.sent.text.strip().endswith("?"):
                    fl.add("hypothetical")
                out[k] = fl
                for k2, e2 in remaining:
                    if (e2.start, e2.end) == (e.start, e.end):
                        out[k2] = fl
            done = {(e.start, e.end) for _, e in batch}
            remaining = [(k, e) for k, e in remaining if (e.start, e.end) not in done]
        doc.ents = []
        return out

    def flags(self, doc, spans: list[tuple[int, int]]) -> list[set]:
        """For each (start, end) character span in the doc, its set of ConText flags (empty = affirmed)."""
        if not spans:
            return []
        return self._flags_for(doc, spans)

    def query_intent(self, query: str, content_spans: list[tuple[int, int]]):
        """(intent flags among negated/historical/family, [(start, end)] of ConText cue words in the query)."""
        doc = self.parse(query, line_based=False)
        flags = self.flags(doc, content_spans) if content_spans else []
        intent = set()
        for f in flags:
            intent |= f & set(INTENT_FLAGS)
        from spacy.util import filter_spans
        spans = [sp for sp in (doc.char_span(a, b, label="TARGET", alignment_mode="expand")
                               for a, b in content_spans) if sp is not None]
        try:
            # two content words inside one spaCy token (e.g. "pt/provider") expand to the same or overlapping
            # spans, which spaCy refuses as entities: keep the longest non-overlapping ones (cue finding only)
            doc.ents = filter_spans(spans)
            doc = self.context(doc)
            cues = []
            for m in doc._.context_graph.modifiers:
                s, e = m.modifier_span
                cues.append((doc[s].idx, doc[e - 1].idx + len(doc[e - 1].text)))
        finally:
            doc.ents = []
        return intent, cues


def counts_for(flags: set, intent: set) -> bool:
    """Does a mention with these flags count for a query with this intent? (masterplan 3.2)"""
    if intent:
        return bool(flags & intent)
    return not flags
