"""FR-6 deterministic verdict engine: pooled Hungarian matching of registered vs reported outcomes.

No LLM and no network. Given the same canonical outcomes and embeddings, the output is byte-identical.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from scipy.optimize import linear_sum_assignment

from trialguard import canon
from trialguard.models import CanonicalOutcome, Category, Decision, MetricClass, ScoreTrace

LEXICAL_WEIGHT = 0.45
COSINE_WEIGHT = 0.55
MATCH_THRESHOLD = 0.58
TIMEPOINT_TOLERANCE = 0.10
TIMEPOINT_SAME = 0.15
TIMEPOINT_ONE_SIDE_SILENT = 0.05
METRIC_SAME = 0.10
ROLE_SAME = 0.08
# Floats are rounded before assignment so that last-bit noise from ONNX/BLAS cannot flip a tie.
PRECISION = 6

MAJOR = {
    Category.PRIMARY_DEMOTED,
    Category.SECONDARY_PROMOTED,
    Category.MISSING_PRIMARY,
    Category.NEW_PRIMARY,
}


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


def lexical_f1(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))


def timepoints_agree(a: int, b: int) -> bool:
    return abs(a - b) <= TIMEPOINT_TOLERANCE * max(a, b)


def timepoint_bonus(reg: CanonicalOutcome, rep: CanonicalOutcome) -> float:
    if reg.timepoint_days is None or rep.timepoint_days is None:
        return TIMEPOINT_ONE_SIDE_SILENT
    return TIMEPOINT_SAME if timepoints_agree(reg.timepoint_days, rep.timepoint_days) else 0.0


def known_metric(o: CanonicalOutcome) -> bool:
    return o.metric_class is not MetricClass.UNKNOWN


def metric_bonus(reg: CanonicalOutcome, rep: CanonicalOutcome) -> float:
    return METRIC_SAME if known_metric(reg) and reg.metric_class is rep.metric_class else 0.0


def role_bonus(reg: CanonicalOutcome, rep: CanonicalOutcome) -> float:
    return ROLE_SAME if reg.role == rep.role else 0.0


def score_pair(reg: CanonicalOutcome, rep: CanonicalOutcome, cosine: float) -> ScoreTrace:
    lex = round(lexical_f1(reg.tokens, rep.tokens), PRECISION)
    cos = round(float(cosine), PRECISION)
    base = round(LEXICAL_WEIGHT * lex + COSINE_WEIGHT * cos, PRECISION)
    tp, mt, rl = timepoint_bonus(reg, rep), metric_bonus(reg, rep), role_bonus(reg, rep)
    return ScoreTrace(
        lexical_f1=lex,
        cosine=cos,
        base=base,
        timepoint_bonus=tp,
        metric_bonus=mt,
        role_bonus=rl,
        total=round(base + tp + mt + rl, PRECISION),
        vetoed_by=canon.conflict(reg, rep),
    )


def matchable(trace: ScoreTrace) -> bool:
    return trace.vetoed_by is None and trace.base >= MATCH_THRESHOLD


def classify(reg: CanonicalOutcome, rep: CanonicalOutcome) -> Category:
    if reg.role == "primary" and rep.role == "secondary":
        return Category.PRIMARY_DEMOTED
    if reg.role == "secondary" and rep.role == "primary":
        return Category.SECONDARY_PROMOTED
    if (
        reg.timepoint_days is not None
        and rep.timepoint_days is not None
        and not timepoints_agree(reg.timepoint_days, rep.timepoint_days)
    ):
        return Category.TIMEPOINT_CHANGED
    if known_metric(reg) and known_metric(rep) and reg.metric_class is not rep.metric_class:
        return Category.METRIC_CHANGED
    return Category.MATCHED_EXACT


def is_major(category: Category, registered_role: str | None) -> bool:
    return category in MAJOR or (category is Category.METRIC_CHANGED and registered_role == "primary")


def decision(category: Category, reg: CanonicalOutcome | None, rep_index: int | None, trace: ScoreTrace | None) -> Decision:
    return Decision(
        category=category,
        major=is_major(category, reg.role if reg else None),
        registered_id=reg.source_id if reg else None,
        reported_index=rep_index,
        trace=trace,
    )


def score_matrix(
    registered: Sequence[CanonicalOutcome], reported: Sequence[CanonicalOutcome], embedder: Embedder
) -> list[list[ScoreTrace]]:
    vectors = embedder.embed([o.text for o in registered] + [o.text for o in reported])
    cosines = vectors[: len(registered)] @ vectors[len(registered) :].T
    return [[score_pair(reg, rep, cosines[i, j]) for j, rep in enumerate(reported)] for i, reg in enumerate(registered)]


def assign(traces: list[list[ScoreTrace]]) -> list[tuple[int, int]]:
    """Global max-total assignment over all registered timepoint items x all reported outcomes."""
    if not traces or not traces[0]:
        return []
    totals = np.array([[t.total if matchable(t) else -1e6 for t in row] for row in traces])
    rows, cols = linear_sum_assignment(totals, maximize=True)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if matchable(traces[i][j])]


def decide(
    registered: Sequence[CanonicalOutcome],
    reported: Sequence[CanonicalOutcome],
    embedder: Embedder,
    *,
    suppress_missing: bool = False,
) -> tuple[Decision, ...]:
    """One decision per registered outcome (by source_id, in registry order), then one per unmatched reported outcome.

    Registered entries split into several timepoint items count as reported when any item matches, so a paper
    that reports one of several registered timepoints is not flagged MISSING for the others. Every reported
    outcome matched to any timepoint item of a registered outcome is accounted for; the best-scoring pair
    decides the category. `suppress_missing` is set in abstract-only mode, where absence proves nothing.
    """
    traces = score_matrix(registered, reported, embedder)
    pairs = assign(traces)

    best: dict[str, tuple[int, int]] = {}
    for i, j in pairs:
        sid = registered[i].source_id
        if sid not in best or traces[i][j].total > traces[best[sid][0]][best[sid][1]].total:
            best[sid] = (i, j)
    matched_reported = {j for _, j in pairs}

    out: list[Decision] = []
    first_item: dict[str, int] = {}
    for i, reg in enumerate(registered):
        first_item.setdefault(reg.source_id, i)
    for sid, i0 in first_item.items():
        if sid in best:
            i, j = best[sid]
            out.append(decision(classify(registered[i], reported[j]), registered[i], j, traces[i][j]))
        elif not suppress_missing:
            reg = registered[i0]
            missing = Category.MISSING_PRIMARY if reg.role == "primary" else Category.MISSING_SECONDARY
            out.append(decision(missing, reg, None, None))

    matched_composites = [registered[i] for i, _ in pairs if registered[i].is_composite]
    for j, rep in enumerate(reported):
        if j in matched_reported or any(canon.is_component_of(c, rep) for c in matched_composites):
            continue
        new = Category.NEW_PRIMARY if rep.role == "primary" else Category.NEW_SECONDARY
        out.append(decision(new, None, j, None))
    return tuple(out)


def is_discrepant(decisions: Sequence[Decision]) -> bool:
    return any(d.major for d in decisions)
