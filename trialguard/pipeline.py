"""End-to-end audit: identifier -> registry + paper -> blind extraction -> deterministic verdict."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import httpx

from trialguard import canon, verdict
from trialguard.extract import extract
from trialguard.llm import LLMClient
from trialguard.models import AlignedOutcome, AuditResult, Paper
from trialguard.paper import abstract_only, fetch_abstract, fetch_oa_paper, parse_pdf
from trialguard.registry import fetch_registry, resolve
from trialguard.verdict import Embedder


class PaperUnavailable(Exception):
    """No open-access full text, uploaded PDF, or abstract could be found for the trial's paper."""


def load_paper(ids, client: httpx.Client, pdf: bytes | None) -> Paper:
    if pdf is not None:
        return parse_pdf(pdf)
    if ids.pmcid:
        paper = fetch_oa_paper(ids.pmcid, client)
        if paper is not None and paper.text.strip():
            return paper
    abstract = fetch_abstract(ids, client)
    if abstract:
        return abstract_only(abstract)
    raise PaperUnavailable(ids.nct_id)


_ROLE_RANK = {"unspecified": 0, "secondary": 1, "primary": 2}
# The same statement is usually most explicit in the methods or the results; a table row is terse.
_QUOTE_SECTION_RANK = {"methods": 2, "results": 2, "table": 0}


@dataclass
class _ReportedCluster:
    indices: list[int]
    timepoint: int | None


def _dedupe_reported(
    extracted: Sequence[AlignedOutcome],
) -> list[tuple[int, AlignedOutcome]]:
    """One verdict input per distinct canonical measure, in extraction order.

    Copies of one measure from the abstract, the results and a table collapse to a single entry that keeps the
    strongest stated role and the best quote: a methods or results statement ahead of a table row, then the
    highest quote score. Two reports only collapse when their canonical measures are identical and their
    timepoints agree or one is silent, so "clinical pregnancy rate/embryo transfer" and
    "clinical pregnancy rate/cycles" stay distinct. The returned index is the representative's position in
    `extracted`, so `reported_index` keeps pointing at a real entry of `AuditResult.reported`.
    """
    clusters: dict[str, list[_ReportedCluster]] = {}
    ordered: list[_ReportedCluster] = []
    for index, item in enumerate(extracted):
        if not item.aligned:
            continue
        canonical = canon.canonicalize_reported(item, index)
        for cluster in clusters.setdefault(canonical.text, []):
            if not _timepoints_compatible(cluster.timepoint, canonical.timepoint_days):
                continue
            cluster.indices.append(index)
            cluster.timepoint = cluster.timepoint or canonical.timepoint_days
            break
        else:
            cluster = _ReportedCluster(indices=[index], timepoint=canonical.timepoint_days)
            clusters[canonical.text].append(cluster)
            ordered.append(cluster)
    return [_collapse(extracted, cluster) for cluster in ordered]


def _timepoints_compatible(left: int | None, right: int | None) -> bool:
    return left is None or right is None or left == right


def _quote_preference(item: AlignedOutcome) -> tuple[int, float]:
    section = item.outcome.section.strip().lower()
    return (_QUOTE_SECTION_RANK.get(section, 1), item.quote_score)


def _collapse(
    extracted: Sequence[AlignedOutcome], cluster: _ReportedCluster
) -> tuple[int, AlignedOutcome]:
    best = max(cluster.indices, key=lambda index: _quote_preference(extracted[index]))
    role = max(
        (extracted[index].outcome.reported_role for index in cluster.indices),
        key=_ROLE_RANK.__getitem__,
    )
    item = extracted[best]
    return best, AlignedOutcome(
        outcome=item.outcome.model_copy(update={"reported_role": role}),
        quote_score=item.quote_score,
        quote_start=item.quote_start,
        quote_end=item.quote_end,
    )


def audit(
    identifier: str,
    *,
    client: httpx.Client,
    llm: LLMClient,
    embedder: Embedder,
    pdf: bytes | None = None,
) -> AuditResult:
    ids = resolve(identifier, client)
    registry = fetch_registry(ids.nct_id, client, ids.publication_date)
    paper = load_paper(ids, client, pdf)

    extracted, usage = extract(paper, llm)
    # Only quotes found in the paper feed the verdict; every extracted outcome stays in the result so the
    # alignment rate is measurable. Copies of one measure are collapsed into a single verdict input, the
    # duplicates stay in `reported` but are not scored. `positions[j]` maps a verdict index back into
    # `extracted`.
    reported = _dedupe_reported(extracted)
    positions = [index for index, _ in reported]

    registered = [c for o in registry.outcomes for c in canon.canonicalize_registered(o)]
    canonical_reported = [
        canon.canonicalize_reported(outcome, index) for index, outcome in reported
    ]
    decisions = tuple(
        d.model_copy(
            update={
                "reported_index": None if d.reported_index is None else positions[d.reported_index],
                "absorbed": tuple(positions[j] for j in d.absorbed),
            }
        )
        for d in verdict.decide(
            registered, canonical_reported, embedder, suppress_missing=paper.abstract_only
        )
    )
    return AuditResult(
        ids=ids,
        registry=registry,
        paper_source=paper.source,
        reported=extracted,
        decisions=decisions,
        discrepant=verdict.is_discrepant(decisions),
        usage=usage,
    )
