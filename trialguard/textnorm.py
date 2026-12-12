"""Deterministic text normalization and quote alignment (FR-4)."""

from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

ALIGNMENT_THRESHOLD = 92.0
MIN_QUOTE_CHARS = 15
MIN_QUOTE_WORDS = 3
_WORD = re.compile(r"\w+")
_LETTER_RE = re.compile(r"[^\W\d_]")

_DASH_TRANSLATION = {
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2015": "-",
    "\u2212": "-",
    "\u2043": "-",
    "\ufe58": "-",
    "\ufe63": "-",
    "\u00ad": "",
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
    "\u2032": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u201f": '"',
    "\u2033": '"',
}
_DASHES = str.maketrans(_DASH_TRANSLATION)

_LETTER = r"[^\W\d_]"
_WRAP_DASHES = "-\u2010\u2011"
_SIGN_DASHES = "-\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
_SOFT_HYPHEN_WRAP = re.compile("\u00ad\\s*\\n\\s*")
_WRAP_HYPHEN = re.compile(rf"(?<={_LETTER})[{_WRAP_DASHES}]\s*\n\s*(?={_LETTER})")
_SIGNED_NUMBER = re.compile(rf"[{_SIGN_DASHES}]\s*\n\s*(?=\d)")
_WHITESPACE = re.compile(r"\s+")


def normalize_for_alignment(text: str) -> str:
    """NFKC, rejoin hyphen wraps, straighten dashes/quotes, collapse whitespace, lowercase."""
    text = unicodedata.normalize("NFKC", text)
    text = _SOFT_HYPHEN_WRAP.sub("", text)
    text = _WRAP_HYPHEN.sub("", text)
    text = _SIGNED_NUMBER.sub("-", text)
    text = text.translate(_DASHES)
    text = _WHITESPACE.sub(" ", text)
    return text.lower().strip()


_EDGE_PUNCT = ".,;:"


def _token_starts_ends(paper_norm: str, lo: int, hi: int) -> tuple[list[int], list[int]]:
    """Whitespace-token starts and ends from one token before `lo` to one token after `hi`."""
    before = paper_norm.rfind(" ", 0, lo)
    wlo = paper_norm.rfind(" ", 0, max(before, 0)) + 1 if before > 0 else 0
    after = paper_norm.find(" ", hi)
    nxt = paper_norm.find(" ", after + 1) if after != -1 else -1
    whi = len(paper_norm) if nxt == -1 else nxt
    tokens = [(wlo + m.start(), wlo + m.end()) for m in re.finditer(r"\S+", paper_norm[wlo:whi])]
    return [t[0] for t in tokens], [t[1] for t in tokens]


def _best_token_span(paper_norm: str, quote_norm: str, start: int, end: int) -> tuple[float, int, int]:
    """Re-score every token-aligned span near the fuzzy window and keep the one closest to the quote.

    Offsets then never cut a number, percentage or bracket, and a span that drags in a neighbouring word, a
    disjoint piece of a long token, or the prefix of a longer word scores lower than the clean span.
    """
    target = quote_norm.strip(_EDGE_PUNCT + " ")
    starts, ends = _token_starts_ends(paper_norm, start, end)
    best = (0.0, -1, -1)
    for s in starts:
        for e in ends:
            if e <= s:
                continue
            while e > s and paper_norm[e - 1] in _EDGE_PUNCT:
                e -= 1
            score = float(fuzz.ratio(paper_norm[s:e], target))
            if score > best[0] or (score == best[0] and best[1] >= 0 and e - s < best[2] - best[1]):
                best = (score, s, e)
    return best


def _exact_word_match(paper_norm: str, quote_norm: str) -> int:
    before = r"(?<![\w-])" if quote_norm[0].isalnum() else r"(?<!\w)" if quote_norm[0] == "-" else ""
    after = r"(?![\w-])" if quote_norm[-1].isalnum() else ""
    match = re.search(before + re.escape(quote_norm) + after, paper_norm)
    return -1 if match is None else match.start()


def align_quote(paper_norm: str, quote: str) -> tuple[float, int | None, int | None]:
    """Align an LLM quote to normalized paper text; offsets index into paper_norm."""
    quote_norm = normalize_for_alignment(quote)
    if not quote_norm or not paper_norm:
        return 0.0, None, None
    too_short = len(quote_norm) < MIN_QUOTE_CHARS or len(_WORD.findall(quote_norm)) < MIN_QUOTE_WORDS
    if too_short or not _LETTER_RE.search(quote_norm):
        return 0.0, None, None
    if len(quote_norm) > len(paper_norm):
        return 0.0, None, None

    start = _exact_word_match(paper_norm, quote_norm)
    if start != -1:
        return 100.0, start, start + len(quote_norm)

    alignment = fuzz.partial_ratio_alignment(quote_norm, paper_norm)
    if alignment.score < ALIGNMENT_THRESHOLD:
        return float(alignment.score), None, None
    score, start, end = _best_token_span(
        paper_norm, quote_norm, int(alignment.dest_start), int(alignment.dest_end)
    )
    if score < ALIGNMENT_THRESHOLD or start < 0:
        return score, None, None
    return score, start, end
