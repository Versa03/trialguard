"""Deterministic self-consistency consensus over repeated blind extractions.

``consensus(samples)`` takes the aligned outcomes returned by K independent
calls to :func:`trialguard.extract.extract` on the same paper and returns the
outcomes a strict majority of samples agree on.  It is pure Python: the LLM
only contributes extraction samples, never a verdict.

Grouping
--------
Two items from different samples describe the same reported outcome when
``canon.conflict`` does not veto them, their timepoints are compatible, and
their measures match at one of two strictness tiers:

* **Tier 1, overlapping quote spans**: canonical token F1 at least 0.55.
  Several outcomes are often quoted from one table row or sentence, so spans
  overlapping is not enough on its own.
* **Tier 2, non-overlapping or unaligned items** (the same outcome quoted from
  different sections): canonical token sets are equal, or token F1 is at least
  0.80.  Raw text similarity cannot be used here because a cross-section pair
  is usually an exact measure restatement.

The measure text, tokens and timepoint days all come from ``canon.py`` (the
same normalization the verdict uses).  ``canon.conflict`` is a hard veto, and
two measures that carry conflicting numbers (grade 3 vs grade 4, a 2-week vs a
4-week threshold) are never grouped.  Timepoints are compatible when both are
missing, both are within 10% (``12 weeks`` and ``week 12`` are both 84 days),
or exactly one is present and the quote spans overlap.

Groups are formed greedily over deterministically ordered edges (Tier 1 before
Tier 2, then higher F1, then symmetric canonical content).  Two clusters that
already contain items from the same sample are never merged, so distinct
sibling rows in one table cannot chain together through a third sample.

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

from . import canon
from .models import AlignedOutcome, CanonicalOutcome

_OVERLAP_F1 = 0.55
_CROSS_SECTION_F1 = 0.80


@dataclass(frozen=True)
class _Node:
    sample: int
    index: int
    item: AlignedOutcome
    canonical: CanonicalOutcome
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
    members: dict[int, frozenset[int]] = {
        index: frozenset({node.sample}) for index, node in enumerate(nodes)
    }

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for _tier, _f1, _key, left, right in _edges(nodes):
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            continue
        if members[left_root] & members[right_root]:
            continue
        parents[right_root] = left_root
        members[left_root] = members[left_root] | members.pop(right_root)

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
    span = None
    if item.quote_start is not None and item.quote_end is not None:
        span = (item.quote_start, item.quote_end)
    return _Node(
        sample=sample,
        index=index,
        item=item,
        canonical=canon.canonicalize_reported(item, index),
        span=span,
    )


def _edges(nodes: list[_Node]) -> list[tuple[int, float, tuple, int, int]]:
    edges: list[tuple[int, float, tuple, int, int]] = []
    for left in range(len(nodes)):
        for right in range(left + 1, len(nodes)):
            matched = _same_outcome(nodes[left], nodes[right])
            if matched is None:
                continue
            tier, f1 = matched
            edges.append((tier, -f1, _edge_key(nodes[left], nodes[right]), left, right))
    edges.sort(key=lambda edge: edge[:3])
    return edges


def _same_outcome(left: _Node, right: _Node) -> tuple[int, float] | None:
    if left.sample == right.sample:
        return None
    overlapping = (
        left.span is not None
        and right.span is not None
        and _overlaps(left.span, right.span)
    )
    if canon.conflict(left.canonical, right.canonical) is not None:
        return None
    if not _timepoints_compatible(left, right, overlapping):
        return None
    if _numbers_conflict(left, right):
        return None
    f1 = canon._token_f1(left.canonical.tokens, right.canonical.tokens)
    if overlapping:
        return (1, f1) if f1 >= _OVERLAP_F1 else None
    if left.canonical.tokens == right.canonical.tokens or f1 >= _CROSS_SECTION_F1:
        return (2, f1)
    return None


def _timepoints_compatible(left: _Node, right: _Node, overlapping: bool) -> bool:
    left_days = left.canonical.timepoint_days
    right_days = right.canonical.timepoint_days
    if left_days is None and right_days is None:
        return True
    if left_days is None or right_days is None:
        return overlapping
    tolerance = max(1, int(0.10 * max(left_days, right_days)))
    return abs(left_days - right_days) <= tolerance


def _numbers_conflict(left: _Node, right: _Node) -> bool:
    left_numbers = _numbers(left.canonical.tokens)
    right_numbers = _numbers(right.canonical.tokens)
    if not left_numbers or not right_numbers:
        return False
    return not (left_numbers <= right_numbers or right_numbers <= left_numbers)


def _numbers(tokens: frozenset[str]) -> frozenset[str]:
    return frozenset(token for token in tokens if re.search(r"\d", token))


def _overlaps(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return left[0] < right[1] and right[0] < left[1]


def _node_key(node: _Node) -> tuple:
    span_start, span_end = node.span if node.span is not None else (-1, -1)
    outcome = node.item.outcome
    return (
        span_start,
        span_end,
        node.canonical.text,
        node.canonical.timepoint_days if node.canonical.timepoint_days is not None else -1,
        outcome.measure,
        outcome.timepoint_raw or "",
        outcome.metric or "",
        outcome.reported_role,
        outcome.section,
        node.item.quote_score,
        outcome.quote,
    )


def _edge_key(left: _Node, right: _Node) -> tuple:
    left_key, right_key = _node_key(left), _node_key(right)
    return (left_key, right_key) if left_key <= right_key else (right_key, left_key)


def _representative_key(node: _Node) -> tuple:
    span_start, span_end = node.span if node.span is not None else (0, 0)
    return (
        0 if node.span is not None else 1,
        span_start,
        span_end,
        _node_key(node),
        node.sample,
        node.index,
    )


def _output_key(node: _Node) -> tuple:
    span_start, span_end = node.span if node.span is not None else (0, 0)
    return (
        0 if node.span is not None else 1,
        span_start,
        node.canonical.text,
        node.item.outcome.measure,
        span_end,
        node.canonical.timepoint_days if node.canonical.timepoint_days is not None else -1,
        _node_key(node),
        node.sample,
        node.index,
    )
