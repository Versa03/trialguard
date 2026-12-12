"""Deterministic text normalization and quote alignment (FR-4)."""

from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

ALIGNMENT_THRESHOLD = 92.0

_DASHES = str.maketrans(
    {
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
)

_HYPHEN_WRAP = re.compile(r"-\s*\n\s*(?=\w)")
_WHITESPACE = re.compile(r"\s+")


def normalize_for_alignment(text: str) -> str:
    """NFKC, rejoin hyphen wraps, straighten dashes/quotes, collapse whitespace, lowercase."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_DASHES)
    text = _HYPHEN_WRAP.sub("", text)
    text = _WHITESPACE.sub(" ", text)
    return text.lower().strip()


def align_quote(paper_norm: str, quote: str) -> tuple[float, int | None, int | None]:
    """Align an LLM quote to normalized paper text; offsets index into paper_norm."""
    quote_norm = normalize_for_alignment(quote)
    if not quote_norm or not paper_norm:
        return 0.0, None, None

    start = paper_norm.find(quote_norm)
    if start != -1:
        return 100.0, start, start + len(quote_norm)

    alignment = fuzz.partial_ratio_alignment(quote_norm, paper_norm)
    score = float(alignment.score)
    if score < ALIGNMENT_THRESHOLD:
        return score, None, None
    return score, int(alignment.dest_start), int(alignment.dest_end)
