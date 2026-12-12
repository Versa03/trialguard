"""Deterministic text normalization and quote alignment (FR-4)."""

from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

ALIGNMENT_THRESHOLD = 92.0
MIN_QUOTE_CHARS = 15
MIN_QUOTE_WORDS = 3
_WORD = re.compile(r"\w*[^\W\d_]\w*")
_TOKEN_CORE = re.compile(r"^\W+|\W+$")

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


def _token_bounds(paper_norm: str, i: int) -> tuple[int, int]:
    start = paper_norm.rfind(" ", 0, i) + 1
    end = paper_norm.find(" ", i)
    return start, len(paper_norm) if end == -1 else end


def _core(text: str) -> str:
    return _TOKEN_CORE.sub("", text)


def _keep_cut_token(
    paper_norm: str, quote_norm: str, token: tuple[int, int], fragment: str, at_end: bool
) -> bool:
    """A token cut by the alignment window is kept whole if mostly inside it or matched by the quote's edge token."""
    core = _core(paper_norm[token[0] : token[1]])
    if not core:
        return False
    if len(_core(fragment)) * 2 >= len(core) or core in quote_norm:
        return True
    edge = quote_norm.split()[-1 if at_end else 0]
    piece = _core(fragment)
    return bool(piece) and (_core(edge).startswith(piece) if at_end else _core(edge).endswith(piece))


def _snap_to_tokens(paper_norm: str, quote_norm: str, start: int, end: int) -> tuple[int, int]:
    """Snap fuzzy offsets to whitespace-delimited tokens so numbers, % and brackets stay intact."""
    while start < end and paper_norm[start] == " ":
        start += 1
    while end > start and paper_norm[end - 1] == " ":
        end -= 1
    if start == end:
        return start, end
    first = _token_bounds(paper_norm, start)
    if first[0] < start:
        if _keep_cut_token(paper_norm, quote_norm, first, paper_norm[start : first[1]], at_end=False):
            start = first[0]
        else:
            start = min(first[1] + 1, end)
    last = _token_bounds(paper_norm, end - 1)
    if last[1] > end:
        if _keep_cut_token(paper_norm, quote_norm, last, paper_norm[last[0] : end], at_end=True):
            end = last[1]
        else:
            end = max(last[0] - 1, start)
    while end > start and paper_norm[end - 1] in ".,;:":
        end -= 1
    return start, max(start, end)


def _exact_word_match(paper_norm: str, quote_norm: str) -> int:
    match = re.search(rf"(?<![\w-]){re.escape(quote_norm)}(?![\w-])", paper_norm)
    return -1 if match is None else match.start()


def align_quote(paper_norm: str, quote: str) -> tuple[float, int | None, int | None]:
    """Align an LLM quote to normalized paper text; offsets index into paper_norm."""
    quote_norm = normalize_for_alignment(quote)
    if not quote_norm or not paper_norm:
        return 0.0, None, None
    if len(quote_norm) < MIN_QUOTE_CHARS or len(_WORD.findall(quote_norm)) < MIN_QUOTE_WORDS:
        return 0.0, None, None
    if len(quote_norm) > len(paper_norm):
        return 0.0, None, None

    start = _exact_word_match(paper_norm, quote_norm)
    if start != -1:
        return 100.0, start, start + len(quote_norm)

    alignment = fuzz.partial_ratio_alignment(quote_norm, paper_norm)
    score = float(alignment.score)
    if score < ALIGNMENT_THRESHOLD:
        return score, None, None
    start, end = _snap_to_tokens(
        paper_norm, quote_norm, int(alignment.dest_start), int(alignment.dest_end)
    )
    if start == end:
        return score, None, None
    return score, start, end
