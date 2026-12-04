"""Cut each visit's sources into passages (protocol 3.1, step 2).

Windows of PASSAGE_WORDS words that start every PASSAGE_WORDS - PASSAGE_OVERLAP words, within one source, so a
passage never mixes two sources. Then the token check: each cross-encoder's tokenizer (S5's and S5b's) gives a budget,
PASSAGE_TOKEN_LIMIT minus its own prompt, task text and longest query; a window over any budget is split until every
piece fits all of them, and the same split passages go to every model. So no model ever truncates a passage, whichever
models are run.

A "word" is a run of non-space characters. Each word keeps the whitespace after it, so a passage keeps its line
breaks (one transcript row or one "column: value" field per line), which ConText uses as sentence boundaries.
"""
import re
from dataclasses import dataclass

from pipeline import config


@dataclass(frozen=True)
class Passage:
    visit: int
    source: str          # the source's kind (note, transcript, structured, ...)
    index: int           # position within the visit
    text: str


def windows(words, size=config.PASSAGE_WORDS, overlap=config.PASSAGE_OVERLAP):
    """Word windows: [0:size], [step:step+size], ... with step = size - overlap; the last window ends at the last
    word, and no window lies wholly inside the one before it. An empty source gives no window."""
    if size <= overlap:
        raise ValueError("passage size must be larger than the overlap")
    if not words:
        return []
    step = size - overlap
    out = []
    start = 0
    while True:
        out.append(words[start:start + size])
        if start + size >= len(words):
            return out
        start += step


def words_of(text):
    """The text's words, each with its trailing whitespace; "".join(words_of(t)) == t without leading space."""
    return re.findall(r"\S+\s*", text)


def join(words):
    return "".join(words).strip()


def fits(text, limits):
    """True if the text is within every (count_tokens, budget) limit."""
    return all(count(text) <= budget for count, budget in limits)


def split_to_fit(words, limits):
    """Split a word list into consecutive pieces that each fit every (count_tokens, budget) limit, greedily (each
    piece as long as it can be), never splitting a word; a single word over a budget stays whole.

    Each piece's end is found by binary search over its length, about log2(250) = 8 tokenizations a piece instead of
    one per word: a piece's token count only grows as words are added, so this gives the same pieces as adding one
    word at a time."""
    pieces, start, n = [], 0, len(words)
    while start < n:
        lo, hi = start + 1, n                     # words[start:lo] is taken (one word at least); find the longest fit
        if fits(join(words[start:hi]), limits):
            lo = hi
        else:
            while hi - lo > 1:                    # words[start:hi] does not fit
                mid = (lo + hi) // 2
                if fits(join(words[start:mid]), limits):
                    lo = mid
                else:
                    hi = mid
        pieces.append(words[start:lo])
        start = lo
    return pieces


def split_to_budget(words, count_tokens, budget):
    """split_to_fit with one tokenizer: pieces of at most `budget` tokens as counted by `count_tokens`."""
    return split_to_fit(words, [(count_tokens, budget)])


def build_passages(corpus, size=config.PASSAGE_WORDS, overlap=config.PASSAGE_OVERLAP, count_tokens=None,
                   budget=None, limits=None):
    """All passages of all visits, in visit order. The token check: `limits` is a list of (count_tokens, budget)
    pairs, one per cross-encoder tokenizer (S5's and S5b's); a window over any of them is split until every piece fits
    all. `count_tokens` and `budget` give a single pair. Returns (passages, number of windows that were split)."""
    limits = list(limits or [])
    if count_tokens is not None:
        limits.append((count_tokens, budget))
    passages, n_split = [], 0
    for vid in corpus.visits:
        i = 0
        for src in corpus.docs[vid]:
            for win in windows(words_of(src.text), size, overlap):
                pieces = [win]
                if limits and not fits(join(win), limits):
                    pieces = split_to_fit(win, limits)
                    n_split += 1
                for piece in pieces:
                    passages.append(Passage(vid, src.kind, i, join(piece)))
                    i += 1
    return passages, n_split


def structured_on_every_passage(corpus, size=config.PASSAGE_WORDS, overlap=config.PASSAGE_OVERLAP):
    """Sensitivity setting of section 4.4: the structured fields repeated on every passage instead of once."""
    passages = []
    for vid in corpus.visits:
        structured = "\n".join(s.text for s in corpus.docs[vid] if s.kind == "structured")
        i = 0
        for src in corpus.docs[vid]:
            if src.kind == "structured":
                continue
            for win in windows(words_of(src.text), size, overlap):
                passages.append(Passage(vid, src.kind, i, (structured + "\n" + join(win)).strip()))
                i += 1
    return passages
