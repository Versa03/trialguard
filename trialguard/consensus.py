"""Deterministic self-consistency consensus over repeated blind extractions.

``consensus(samples)`` takes the aligned outcomes returned by K independent
calls to :func:`trialguard.extract.extract` on the same paper and returns the
outcomes a strict majority of samples agree on.  It is pure Python: the LLM
only contributes extraction samples, never a verdict.

Grouping
--------
Two items from different samples describe the same reported outcome when

* both quotes aligned, their quote spans overlap, and their measures and
  timepoints are compatible; or
* at least one quote did not align and their normalized measure and timepoint
  are equal (the fallback required for unaligned items).

Quote overlap alone is not enough: several outcomes are often quoted from one
table row or sentence, so measures are also compared.  Measures are compatible
when their normalized text is equal or their significant-token Jaccard overlap
is at least 0.75 (plurals and number words are folded), which joins variants
such as "6 minute walk distance" and "six minute walk distance" but keeps
"fatigue" and "nausea" apart.  Timepoints must be equal after normalization.
Metrics are deliberately not part of the identity: the model varies
"proportion" and "incidence" for the same reported outcome, and grouping on
them would reject real agreement.

Majority
--------
A group is kept when it has items from at least ``K // 2 + 1`` distinct samples
(2 of 3, both of 2, 3 of 5).  Everything else, including singletons, is dropped.

Representative and order
------------------------
Each group's representative is its earliest-spanning member, with ties broken
by canonical content and only then by sample index.  Kept items are sorted by
quote start and then measure.  Both rules are independent of the order in which
the K samples are supplied.

Unaligned items
---------------
The verdict consumes only aligned outcomes (see ``pipeline.audit``), but
consensus still keeps unaligned items that survive the majority and returns
them after the aligned ones.  They stay in ``AuditResult.reported``, so the
alignment-rate metric (``aligned / len(reported)``) still measures extraction
quality instead of silently becoming 100%.

``K == 1`` is the legacy path and returns the single sample unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .models import AlignedOutcome, ExtractedOutcome
from .textnorm import normalize_for_alignment

_MEASURE_JACCARD = 0.75
_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "during",
        "for",
        "from",
        "in",
        "of",
        "on",
        "or",
        "per",
        "the",
        "to",
        "versus",
        "vs",
        "with",
    }
)
_NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
}


@dataclass(frozen=True)
class _Node:
    sample: int
    index: int
    item: AlignedOutcome
    norm_measure: str
    tokens: frozenset[str]
    timepoint: tuple[str, ...]
    norm_metric: str
    span: tuple[int, int] | None


def consensus(samples: Sequence[Sequence[AlignedOutcome]]) -> tuple[AlignedOutcome, ...]:
    """Return the deterministic strict-majority consensus of K extraction samples."""
    sample_list = [tuple(sample) for sample in samples]
    if not sample_list:
        return ()
    if len(sample_list) == 1:
        return sample_list[0]

    nodes = [
        _node(sample_index, item_index, item)
        for sample_index, sample in enumerate(sample_list)
        for item_index, item in enumerate(sample)
    ]
    parents = list(range(len(nodes)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    for left in range(len(nodes)):
        for right in range(left + 1, len(nodes)):
            if _same_outcome(nodes[left], nodes[right]):
                union(left, right)

    groups: dict[int, list[_Node]] = {}
    for index, node in enumerate(nodes):
        groups.setdefault(find(index), []).append(node)

    threshold = len(sample_list) // 2 + 1
    representatives = [
        min(group, key=_representative_key)
        for group in groups.values()
        if len({node.sample for node in group}) >= threshold
    ]
    representatives.sort(key=_output_key)
    return tuple(node.item for node in representatives)


def _node(sample: int, index: int, item: AlignedOutcome) -> _Node:
    outcome = item.outcome
    span = None
    if item.quote_start is not None and item.quote_end is not None:
        span = (item.quote_start, item.quote_end)
    return _Node(
        sample=sample,
        index=index,
        item=item,
        norm_measure=normalize_for_alignment(outcome.measure),
        tokens=frozenset(_tokens(outcome.measure)),
        timepoint=_timepoint_key(outcome),
        norm_metric=normalize_for_alignment(outcome.metric or ""),
        span=span,
    )


def _tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for word in _TOKEN.findall(normalize_for_alignment(text)):
        if word in _STOPWORDS:
            continue
        word = _NUMBER_WORDS.get(word, word)
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        tokens.add(word)
    return tokens


def _timepoint_key(outcome: ExtractedOutcome) -> tuple[str, ...]:
    return tuple(sorted(_tokens(outcome.timepoint_raw or "")))


def _same_outcome(left: _Node, right: _Node) -> bool:
    if left.sample == right.sample:
        return False
    if left.timepoint != right.timepoint:
        return False
    if left.span is not None and right.span is not None:
        return _overlaps(left.span, right.span) and _measures_compatible(left, right)
    return left.norm_measure == right.norm_measure


def _overlaps(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return left[0] < right[1] and right[0] < left[1]


def _measures_compatible(left: _Node, right: _Node) -> bool:
    if left.norm_measure == right.norm_measure:
        return True
    if not left.tokens or not right.tokens:
        return False
    return len(left.tokens & right.tokens) / len(left.tokens | right.tokens) >= _MEASURE_JACCARD


def _representative_key(node: _Node) -> tuple:
    span_start, span_end = node.span if node.span is not None else (0, 0)
    return (
        0 if node.span is not None else 1,
        span_start,
        span_end,
        node.norm_measure,
        node.timepoint,
        node.norm_metric,
        node.item.outcome.measure,
        node.sample,
        node.index,
    )


def _output_key(node: _Node) -> tuple:
    span_start, span_end = node.span if node.span is not None else (0, 0)
    return (
        0 if node.span is not None else 1,
        span_start,
        node.norm_measure,
        node.item.outcome.measure,
        span_end,
        node.timepoint,
        node.norm_metric,
        node.sample,
        node.index,
    )
