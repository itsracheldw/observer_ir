"""Passages (masterplan 3.1): 250-word windows with a 50-word overlap within each source. Line-based sources
(transcript, structured, survey, lab) pack whole lines, so no line is cut (a single line longer than the window
is the one exception: it is split by words and counted). Then every passage is fitted to the cross-encoder's
token limit (fit_to_tokens)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Passage:
    pid: str          # v<visit>-<source>-<n>
    visit: int
    source: str       # source name, e.g. note-1, transcript
    kind: str         # source kind
    n: int
    text: str
    hash: str         # SHA-1 of the text, the cache key


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


@dataclass
class PassageReport:
    long_lines_split: int = 0
    windows_split_for_tokens: int = 0
    total: int = 0
    per_visit: dict = field(default_factory=dict)


def word_windows(words: list, size: int, overlap: int) -> list[tuple[int, int]]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("passage size must be positive and larger than the overlap")
    if not words:
        return []
    step = size - overlap
    spans, start = [], 0
    while True:
        end = min(start + size, len(words))
        spans.append((start, end))
        if end >= len(words):
            break
        start += step
    return spans


def line_windows(lines: list[str], size: int, overlap: int, report: PassageReport) -> list[list[str]]:
    """Pack whole lines into windows of at most `size` words, carrying back whole lines totalling at most
    `overlap` words; a line longer than `size` becomes its own word windows."""
    units = []
    for ln in lines:
        words = ln.split()
        if len(words) > size:
            report.long_lines_split += 1
            units.extend(" ".join(words[a:b]) for a, b in word_windows(words, size, overlap))
        elif words:
            units.append(ln)
    out, i = [], 0
    while i < len(units):
        win, count, j = [], 0, i
        while j < len(units) and (not win or count + len(units[j].split()) <= size):
            win.append(units[j])
            count += len(units[j].split())
            j += 1
        out.append(win)
        if j >= len(units):
            break
        back, k = 0, j
        while k - 1 > i and back + len(units[k - 1].split()) <= overlap:
            k -= 1
            back += len(units[k].split())
        i = k
    return out


def make_passages(docs: dict, size: int, overlap: int, structured_everywhere: bool = False):
    report = PassageReport()
    out = []
    for vid in sorted(docs):
        doc = docs[vid]
        struct_text = ""
        if structured_everywhere:
            s = [src for src in doc.sources if src.kind == "structured"]
            struct_text = "\n".join(s[0].lines) if s else ""
        for src in doc.sources:
            if structured_everywhere and src.kind == "structured":
                continue
            if src.line_based:
                texts = ["\n".join(w) for w in line_windows(src.lines, size, overlap, report)]
            else:
                words = " ".join(src.lines).split()
                texts = [" ".join(words[a:b]) for a, b in word_windows(words, size, overlap)]
            for n, t in enumerate(texts, 1):
                if struct_text:
                    t = struct_text + "\n" + t
                out.append(Passage(f"v{vid}-{src.name}-{n}", vid, src.name, src.kind, n, t, text_hash(t)))
    report.total = len(out)
    for p in out:
        report.per_visit[p.visit] = report.per_visit.get(p.visit, 0) + 1
    return out, report


def _halves(text: str):
    if "\n" in text.strip():
        lines = text.split("\n")
        if len(lines) > 1:
            mid = len(lines) // 2
            return "\n".join(lines[:mid]), "\n".join(lines[mid:])
    words = text.split()
    if len(words) < 2:
        return None
    mid = len(words) // 2
    return " ".join(words[:mid]), " ".join(words[mid:])


def fit_to_tokens(passages, count_fn, limit: int, report: PassageReport | None = None):
    """Split every passage whose (longest query, passage) pair is over `limit` tokens, at line or word
    boundaries, until each piece fits; renumber within each source. count_fn(text) -> tokens of the pair."""
    report = report or PassageReport()
    fitted = []
    for p in passages:
        queue, pieces = [p.text], []
        split = False
        while queue:
            t = queue.pop(0)
            if count_fn(t) <= limit:
                pieces.append(t)
                continue
            h = _halves(t)
            if h is None:
                raise ValueError(f"passage {p.pid}: a single word is over the token limit")
            split = True
            queue = [h[0], h[1]] + queue
        report.windows_split_for_tokens += int(split)
        fitted.append((p, pieces))
    out, counters = [], {}
    for p, pieces in fitted:
        for t in pieces:
            key = (p.visit, p.source)
            counters[key] = counters.get(key, 0) + 1
            n = counters[key]
            out.append(Passage(f"v{p.visit}-{p.source}-{n}", p.visit, p.source, p.kind, n, t, text_hash(t)))
    report.total = len(out)
    per = {}
    for p in out:
        per[p.visit] = per.get(p.visit, 0) + 1
    report.per_visit = per
    return out, report


def passages_key(passages) -> str:
    h = hashlib.sha256()
    for p in passages:
        h.update(p.pid.encode())
        h.update(p.hash.encode())
    return h.hexdigest()[:16]
