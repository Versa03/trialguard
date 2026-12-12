"""FR-6 deterministic verdict engine: pooled Hungarian matching of registered vs reported outcomes.

No LLM and no network. Given the same canonical outcomes and embeddings, the output is byte-identical.
"""

from __future__ import annotations

import re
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

# How an outcome is summarised, not what was measured. Left in, it makes "change from baseline in pain score"
# and "change from baseline in depression score" look alike to both the token overlap and the embedding.
FRAMING = re.compile(
    r"\b(?:mean |median |percent(?:age)? |absolute |relative )?change (?:from baseline )?(?:in |of )?"
    r"|\bfrom baseline\b"
    r"|\b(?:number|proportion|percent(?:age)?|rate|incidence|occurrence|frequency) of "
    r"(?:participants|patients|subjects|people|individuals)?(?: with| who (?:had|experienced))?"
    r"|\btime to (?:first )?"
    r"|\b(?:participants|patients|subjects) (?:with|who (?:had|experienced))\b"
    r"|\b(?:mean|median)\b"
)
FRAMING_TOKENS = frozenset(
    {"mean", "median", "change", "baseline", "number", "proportion", "percentage", "percent", "incidence",
     "occurrence", "frequency", "participants", "patients", "subjects", "people", "individuals", "time", "first",
     "patient", "participant", "subject", "individual", "person",
     "score", "scores", "scale", "scales", "index", "level", "levels", "value", "values",
     "from", "in", "of", "with", "who", "had", "experienced", "at", "to", "the", "a", "an", "by", "for", "and", "or"}
)


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


def matching_text(text: str) -> str:
    stripped = " ".join(FRAMING.sub(" ", text).split())
    return stripped or text


def matching_tokens(tokens: frozenset[str]) -> frozenset[str]:
    return (tokens - FRAMING_TOKENS) or tokens


def lexical_f1(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))


def timepoints_agree(a: int, b: int) -> bool:
    return abs(a - b) <= TIMEPOINT_TOLERANCE * max(a, b)


def timepoint_bonus(reg: CanonicalOutcome, rep: CanonicalOutcome) -> float:
    """+0.05 whenever either side is silent, including both: silence is not evidence of a change."""
    if reg.timepoint_days is None or rep.timepoint_days is None:
        return TIMEPOINT_ONE_SIDE_SILENT
    return TIMEPOINT_SAME if timepoints_agree(reg.timepoint_days, rep.timepoint_days) else 0.0


def known_metric(o: CanonicalOutcome) -> bool:
    return o.metric_class is not MetricClass.UNKNOWN


def metric_bonus(reg: CanonicalOutcome, rep: CanonicalOutcome) -> float:
    return METRIC_SAME if known_metric(reg) and reg.metric_class is rep.metric_class else 0.0


def role_bonus(reg: CanonicalOutcome, rep: CanonicalOutcome) -> float:
    return ROLE_SAME if rep.role in ("primary", "secondary") and reg.role == rep.role else 0.0


def score_pair(reg: CanonicalOutcome, rep: CanonicalOutcome, cosine: float) -> ScoreTrace:
    lex = round(lexical_f1(matching_tokens(reg.tokens), matching_tokens(rep.tokens)), PRECISION)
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


def metric_changed(reg: CanonicalOutcome, rep: CanonicalOutcome) -> bool:
    return known_metric(reg) and known_metric(rep) and reg.metric_class is not rep.metric_class


def timepoint_changed(reg: CanonicalOutcome, rep: CanonicalOutcome) -> bool:
    return (
        reg.timepoint_days is not None
        and rep.timepoint_days is not None
        and not timepoints_agree(reg.timepoint_days, rep.timepoint_days)
    )


def classify(reg: CanonicalOutcome, rep: CanonicalOutcome) -> Category:
    """One category per pair, most serious first: a role change, then a metric change (major on a primary
    outcome), then a timepoint change."""
    if reg.role == "primary" and rep.role == "secondary":
        return Category.PRIMARY_DEMOTED
    if reg.role == "secondary" and rep.role == "primary":
        return Category.SECONDARY_PROMOTED
    if metric_changed(reg, rep):
        return Category.METRIC_CHANGED
    if timepoint_changed(reg, rep):
        return Category.TIMEPOINT_CHANGED
    return Category.MATCHED_EXACT


def is_major(category: Category, registered_role: str | None) -> bool:
    return category in MAJOR or (category is Category.METRIC_CHANGED and registered_role == "primary")


def score_matrix(
    registered: Sequence[CanonicalOutcome], reported: Sequence[CanonicalOutcome], embedder: Embedder
) -> list[list[ScoreTrace]]:
    if not registered or not reported:
        return [[] for _ in registered]
    texts = [matching_text(o.text) for o in registered] + [matching_text(o.text) for o in reported]
    vectors = embedder.embed(texts)
    cosines = vectors[: len(registered)] @ vectors[len(registered) :].T
    return [[score_pair(reg, rep, cosines[i, j]) for j, rep in enumerate(reported)] for i, reg in enumerate(registered)]


def group_by_source(registered: Sequence[CanonicalOutcome]) -> dict[str, list[int]]:
    """Registered timepoint items per registered outcome id, in registry order."""
    groups: dict[str, list[int]] = {}
    for i, reg in enumerate(registered):
        groups.setdefault(reg.source_id, []).append(i)
    return groups


def best_item(items: list[int], j: int, traces: list[list[ScoreTrace]]) -> int | None:
    feasible = [i for i in items if matchable(traces[i][j])]
    return max(feasible, key=lambda i: (traces[i][j].total, -i)) if feasible else None


def assign(groups: dict[str, list[int]], n_reported: int, traces: list[list[ScoreTrace]]) -> dict[str, tuple[int, int]]:
    """Global max-weight assignment, one row per registered outcome (its best timepoint item per cell).

    Infeasible cells weigh 0, not a large negative: every feasible total exceeds the threshold, so 0 never
    beats a real match, while a large negative would make the solver prefer more matches over better ones.
    """
    sources = list(groups)
    if not sources or not n_reported:
        return {}
    best = [[best_item(groups[s], j, traces) for j in range(n_reported)] for s in sources]
    weights = np.array([[traces[i][j].total if i is not None else 0.0 for j, i in enumerate(row)] for row in best])
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return {sources[r]: (best[r][c], int(c)) for r, c in zip(rows, cols) if best[r][c] is not None}


def is_sibling_timepoint(
    j: int, matched_j: int, items: list[int], registered: Sequence[CanonicalOutcome],
    reported: Sequence[CanonicalOutcome], traces: list[list[ScoreTrace]],
) -> bool:
    """The same reported measure and metric as the matched report, at another timepoint the registry also lists."""
    rep, twin = reported[j], reported[matched_j]
    if rep.tokens != twin.tokens or rep.metric_class is not twin.metric_class or rep.timepoint_days is None:
        return False
    return any(
        matchable(traces[i][j])
        and registered[i].timepoint_days is not None
        and timepoints_agree(registered[i].timepoint_days, rep.timepoint_days)
        for i in items
    )


def decide(
    registered: Sequence[CanonicalOutcome],
    reported: Sequence[CanonicalOutcome],
    embedder: Embedder,
    *,
    suppress_missing: bool = False,
) -> tuple[Decision, ...]:
    """One decision per registered outcome (by source_id, in registry order), then one per unexplained reported outcome.

    A registered entry split into several timepoints is one row in the assignment, so it can take at most one
    reported outcome and cannot steal another outcome's match. Further reports of the same measure at other
    registered timepoints are listed in `absorbed` instead of being flagged NEW. Components of a matched composite
    are not NEW either. `suppress_missing` is set in abstract-only mode, where absence proves nothing.
    """
    traces = score_matrix(registered, reported, embedder)
    groups = group_by_source(registered)
    matches = assign(groups, len(reported), traces)
    explained = {j for _, j in matches.values()}

    absorbed: dict[str, list[int]] = {s: [] for s in matches}
    for j in range(len(reported)):
        if j in explained:
            continue
        for s, (_, j0) in matches.items():
            if is_sibling_timepoint(j, j0, groups[s], registered, reported, traces):
                absorbed[s].append(j)
                explained.add(j)
                break

    out: list[Decision] = []
    for s, items in groups.items():
        if s in matches:
            i, j = matches[s]
            category = classify(registered[i], reported[j])
            out.append(Decision(
                category=category, major=is_major(category, registered[i].role), registered_id=s,
                reported_index=j, trace=traces[i][j], absorbed=tuple(absorbed[s]),
            ))
        elif not suppress_missing:
            role = registered[items[0]].role
            category = Category.MISSING_PRIMARY if role == "primary" else Category.MISSING_SECONDARY
            out.append(Decision(category=category, major=is_major(category, role), registered_id=s))

    matched_composites = [registered[i] for i, _ in matches.values() if registered[i].is_composite]
    for j, rep in enumerate(reported):
        if j in explained or any(canon.is_component_of(c, rep) for c in matched_composites):
            continue
        category = Category.NEW_PRIMARY if rep.role == "primary" else Category.NEW_SECONDARY
        out.append(Decision(category=category, major=is_major(category, None), reported_index=j))
    return tuple(out)


def is_discrepant(decisions: Sequence[Decision]) -> bool:
    return any(d.major for d in decisions)
