"""S2: BM25 + clinical knowledge (protocol 3.2), and its two halves S2a (expansion only) and S2b (context only).

Query expansion. The query's words are matched against the published vocabularies, longest phrase first (up to
MAX_PHRASE words):
- RxClass drug classes -> their ingredients; RxNorm ingredient <-> brand names (both directions);
- the abbreviation meta-inventory: a short form -> its n senses, each at weight 0.5 / n; a long form -> its short
  forms, each at 0.5.
Each expansion term gets weight 0.5 (EXPANSION_WEIGHT); the query's own words keep 1.0. A short form is only matched
when the query word is not an English stopword and not in core.knowledge's list of ordinary question words, and
only short forms of two characters or more are added, so ordinary words ("as", "it") and single letters do not turn
into abbreviations.

Mention context. medspaCy's ConText (default rules) runs once over every passage, one line at a time (a transcript
row or a "column: value" field is never joined to the next), with every word as a candidate mention. On transcript
lines it reads the spoken words only, after the "[Timestamp] Speaker:" prefix. Each word gets
the set of ConText categories that reach it: negated, historical, family, hypothetical (ConText's "possible" counts
as hypothetical). In transcript passages a sentence ending in "?" makes its words hypothetical (a question, not a
statement). A word with no category is affirmed.

Query intent. ConText also runs on the query. If a query word is negated, historical or family, the query asks about
that status, and only passage mentions with it count; otherwise only affirmed mentions count. The words that carry
the intent ("denied", "history of") are ConText's own modifier words; they are dropped from S2's query, because
they state which mentions count, not what to find. A passage's BM25 score uses the counted mentions only; passage
lengths and IDF stay those of the whole corpus.
"""
import re
from collections import Counter, defaultdict

import numpy as np

from core import knowledge
from pipeline import config
from pipeline.models import bm25

MAX_PHRASE = 6
NEGATED, HISTORICAL, FAMILY, HYPOTHETICAL = 1, 2, 4, 8
FLAG_NAMES = {NEGATED: "negated", HISTORICAL: "historical", FAMILY: "family", HYPOTHETICAL: "hypothetical"}
CATEGORY_FLAGS = {"NEGATED_EXISTENCE": NEGATED, "HISTORICAL": HISTORICAL, "FAMILY": FAMILY,
                  "HYPOTHETICAL": HYPOTHETICAL, "POSSIBLE_EXISTENCE": HYPOTHETICAL}
INTENT_FLAGS = NEGATED | HISTORICAL | FAMILY
TRAILING_CODES = re.compile(r"(\s*\[[^\]]*\])+\s*$")
# "[Timestamp] Speaker: " at the start of a transcript line. ConText's ": no" rule looks backward, so without this
# "Patient: No chest pain" would negate the speaker's name instead of the words after it.
SPEAKER_PREFIX = re.compile(r"^\[[^\]]*\]\s*[^:\[\]]{0,60}:\s*")


# ---------------------------------------------------------------- ConText


class ContextTagger:
    """medspaCy sentence splitting (PyRuSH) and ConText with the default rules; every alphanumeric token is a
    candidate mention."""

    def __init__(self):
        from loguru import logger
        logger.disable("PyRuSH")                 # its debug log prints the text it splits
        import medspacy
        from spacy.language import Language
        from spacy.tokens import Span

        if not Language.has_factory("observer_all_tokens"):
            @Language.component("observer_all_tokens")
            def all_tokens(doc):
                doc.spans["medspacy_spans"] = [Span(doc, t.i, t.i + 1, label="MENTION") for t in doc
                                               if any(ch.isalnum() for ch in t.text)]
                return doc

        self.nlp = medspacy.load(enable=["medspacy_pyrush"])
        for name in [n for n in self.nlp.pipe_names if n != "medspacy_pyrush"]:
            self.nlp.remove_pipe(name)           # medspacy.load adds its target matcher and ConText regardless
        self.nlp.add_pipe("observer_all_tokens")
        self.nlp.add_pipe("medspacy_context", config={"input_span_type": "group", "rules": "default"})
        self.version = medspacy.__version__

    def tag_lines(self, text, questions_hypothetical=False):
        """[(start, end, flags)] for every token of the text that carries a ConText category, plus [(start, end)] of
        the modifier words themselves. Lines are processed one at a time; offsets are into `text`."""
        lines, offset = [], 0
        for line in text.split("\n"):
            skip = 0
            if questions_hypothetical:       # transcript: read the spoken words, not the "[time] Speaker:" prefix
                m = SPEAKER_PREFIX.match(line)
                skip = m.end() if m else 0
            lines.append((offset + skip, line[skip:]))
            offset += len(line) + 1
        tagged, cues = [], []
        docs = self.nlp.pipe([ln for _, ln in lines], batch_size=256)
        for (start, _), doc in zip(lines, docs):
            for span in doc.spans["medspacy_spans"]:
                flags = 0
                for mod in span._.modifiers:
                    flags |= CATEGORY_FLAGS.get(mod.category, 0)
                if flags:
                    tagged.append((start + span.start_char, start + span.end_char, flags))
            for mod in doc._.context_graph.modifiers:
                cue = doc[mod.modifier_span[0]:mod.modifier_span[1]]     # (start token, end token)
                cues.append((start + cue.start_char, start + cue.end_char))
            if questions_hypothetical:
                for sent in doc.sents:
                    if TRAILING_CODES.sub("", sent.text).rstrip().endswith("?"):
                        tagged += [(start + t.idx, start + t.idx + len(t.text), HYPOTHETICAL) for t in sent
                                   if any(ch.isalnum() for ch in t.text)]
        return tagged, cues


def flags_for_terms(analyzed, tagged):
    """The ConText flags of each analyzed term [(term, start, end)], from the tagged spans (flags are OR-ed when a
    word is covered more than once)."""
    out = []
    for _, s, e in analyzed:
        f = 0
        for ts, te, tf in tagged:           # few tagged spans per passage, so a scan is fine
            if ts < e and s < te:
                f |= tf
        out.append(f)
    return out


def passage_mentions(passages, tagger=None):
    """For every passage, [(term, flags)] for its analyzed terms. Runs ConText once per passage."""
    tagger = tagger or ContextTagger()
    out = []
    for p in passages:
        analyzed = bm25.analyze_with_offsets(p.text)
        tagged, _ = tagger.tag_lines(p.text, questions_hypothetical=(p.source == "transcript"))
        out.append(list(zip([t for t, _, _ in analyzed], flags_for_terms(analyzed, tagged))))
    return out


def counts(term, f, intent):
    """Does a mention with flags f count for a query with this intent (0 = affirmed)?"""
    return bool(f & intent) if intent else f == 0


def counted_postings(mentions, intent):
    """S2's postings for one intent: term -> (passage indices, counted mentions)."""
    tf = defaultdict(lambda: ([], []))
    for i, ms in enumerate(mentions):
        c = Counter(t for t, f in ms if counts(t, f, intent))
        for term, n in c.items():
            tf[term][0].append(i)
            tf[term][1].append(n)
    return {t: (np.array(ix), np.array(n, dtype=float)) for t, (ix, n) in tf.items()}


def query_intent(text, tagger):
    """(intent flags, query text with ConText's modifier words removed). Intent is the OR of the negated, historical
    and family flags on the query's words; 0 means affirmed."""
    tagged, cues = tagger.tag_lines(text)
    intent = 0
    for s, e, f in tagged:
        if not any(cs <= s and e <= ce for cs, ce in cues):
            intent |= f & INTENT_FLAGS
    kept, last = [], 0
    for cs, ce in sorted(cues):
        kept.append(text[last:cs])
        last = max(last, ce)
    kept.append(text[last:])
    return intent, " ".join("".join(kept).split())


# ---------------------------------------------------------------- query expansion


def _abbreviation_index():
    """(short form -> senses, long form -> short forms), from the meta-inventory file."""
    ab = knowledge.load()["abbrev"]
    long_to_short = defaultdict(list)
    for sf, senses in ab.items():
        if len(sf) < 2:
            continue
        for lf in senses:
            key = " ".join(re.findall(r"[a-z0-9]+", lf.lower()))
            if key and sf not in long_to_short[key]:
                long_to_short[key].append(sf)
    return ab, long_to_short


def _brand_index():
    """(ingredient -> brands, brand -> ingredients), lowercased keys."""
    brands = {k.lower(): v for k, v in knowledge.load()["brands"].items()}
    reverse = defaultdict(list)
    for ing, bns in brands.items():
        for b in bns:
            reverse[b.lower()].append(ing)
    return brands, reverse


def phrase_expansions(phrase, ab, long_to_short, brands, brand_rev):
    """[(expansion text, weight)] for one query phrase; empty if no vocabulary names it."""
    out = []
    w = config.EXPANSION_WEIGHT
    out += [(m, w) for m in knowledge.class_members(phrase)]
    out += [(b, w) for b in brands.get(phrase, [])]
    out += [(i, w) for i in brand_rev.get(phrase, [])]
    single = " " not in phrase
    sf = phrase.upper()
    if (single and len(phrase) >= 2 and sf in ab and phrase not in bm25.stopwords()
            and phrase not in knowledge._COMMON):
        senses = ab[sf]
        out += [(s, w / len(senses)) for s in senses]
    out += [(s, w) for s in long_to_short.get(phrase, []) if s.lower() != phrase]
    return out


class Expander:
    """Longest-match-first query expansion over the vocabulary files."""

    def __init__(self):
        k = knowledge.load()
        if not (k["classes"] or k["brands"] or k["abbrev"]):
            raise RuntimeError("no vocabulary files in data/vocab: run scripts/update_vocab.py before S2")
        self.ab, self.long_to_short = _abbreviation_index()
        self.brands, self.brand_rev = _brand_index()
        self.meta = k["meta"]

    def expand(self, text):
        """[(matched phrase, [(expansion, weight)])], matching the longest phrase first at each position."""
        words = re.findall(r"[a-z0-9]+", text.lower())
        i, out = 0, []
        while i < len(words):
            for n in range(min(MAX_PHRASE, len(words) - i), 0, -1):
                phrase = " ".join(words[i:i + n])
                exp = phrase_expansions(phrase, self.ab, self.long_to_short, self.brands, self.brand_rev)
                if exp:
                    out.append((phrase, exp))
                    i += n
                    break
            else:
                i += 1
        return out


def weighted_query(text, expansions=()):
    """BM25 query weights: the query's own words at 1.0 each, each expansion's words at its weight (added up)."""
    weights = Counter()
    for t in bm25.analyze(text):
        weights[t] += 1.0
    for _, exp in expansions:
        for phrase, w in exp:
            for t in bm25.analyze(phrase):
                weights[t] += w
    return dict(weights)


# ---------------------------------------------------------------- S2, S2a, S2b


class ClinicalBM25:
    """S2 (expand=True, context=True), S2a (expand only) or S2b (context only), over one BM25 index."""

    def __init__(self, index, mentions=None, expander=None, tagger=None, expand=True, context=True):
        self.index, self.expand, self.context = index, expand, context
        self.expander = expander if expand else None
        self.tagger = tagger
        self._postings = {}
        self.mentions = mentions
        if context and mentions is None:
            raise ValueError("context needs the passage mentions (passage_mentions)")

    def postings(self, intent):
        if intent not in self._postings:
            self._postings[intent] = counted_postings(self.mentions, intent)
        return self._postings[intent]

    def plan(self, text):
        """(weights, intent) for a cleaned query."""
        intent, core_text = (query_intent(text, self.tagger) if self.context else (0, text))
        expansions = self.expander.expand(text) if self.expand else []
        return weighted_query(core_text, expansions), intent

    def score(self, text):
        weights, intent = self.plan(text)
        return self.index.score(weights, self.postings(intent) if self.context else None)


def mention_counts(mentions, weights_terms, passages):
    """{visit: [affirmed, negated, historical, family, hypothetical]} counts of the query's terms in each visit's
    passages (features of the supervised re-ranker). A mention with several flags counts under each."""
    out = defaultdict(lambda: [0, 0, 0, 0, 0])
    terms = set(weights_terms)
    for p, ms in zip(passages, mentions):
        row = out[p.visit]
        for t, f in ms:
            if t not in terms:
                continue
            if f == 0:
                row[0] += 1
            for k, bit in enumerate((NEGATED, HISTORICAL, FAMILY, HYPOTHETICAL), 1):
                if f & bit:
                    row[k] += 1
    return out
