"""Deterministic text normalization and quote alignment (FR-4)."""

from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

ALIGNMENT_THRESHOLD = 92.0
MIN_QUOTE_CHARS = 15
MIN_QUOTE_WORDS = 3
_WORD = re.compile(r"\w+")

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


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch in "-'"


def _snap_to_word_boundaries(paper_norm: str, start: int, end: int) -> tuple[int, int]:
    """Trim boundary spaces/punctuation, then extend only a word cut mid-way."""
    while start < end and not _is_word_char(paper_norm[start]):
        start += 1
    while end > start and not _is_word_char(paper_norm[end - 1]):
        end -= 1
    if start == end:
        return start, end
    while start > 0 and _is_word_char(paper_norm[start - 1]):
        start -= 1
    while end < len(paper_norm) and _is_word_char(paper_norm[end]):
        end += 1
    return start, end


def align_quote(paper_norm: str, quote: str) -> tuple[float, int | None, int | None]:
    """Align an LLM quote to normalized paper text; offsets index into paper_norm."""
    quote_norm = normalize_for_alignment(quote)
    if not quote_norm or not paper_norm:
        return 0.0, None, None
    if len(quote_norm) < MIN_QUOTE_CHARS or len(_WORD.findall(quote_norm)) < MIN_QUOTE_WORDS:
        return 0.0, None, None
    if len(quote_norm) > len(paper_norm):
        return 0.0, None, None

    start = paper_norm.find(quote_norm)
    if start != -1:
        return 100.0, start, start + len(quote_norm)

    alignment = fuzz.partial_ratio_alignment(quote_norm, paper_norm)
    score = float(alignment.score)
    if score < ALIGNMENT_THRESHOLD:
        return score, None, None
    start, end = _snap_to_word_boundaries(
        paper_norm, int(alignment.dest_start), int(alignment.dest_end)
    )
    if start == end:
        return score, None, None
    return score, start, end
