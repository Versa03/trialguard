"""End-to-end audit: identifier -> registry + paper -> blind extraction -> deterministic verdict."""

from __future__ import annotations

import httpx

from trialguard import canon, verdict
from trialguard.extract import extract
from trialguard.llm import LLMClient
from trialguard.models import AuditResult, Paper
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
    reported = tuple(o for o in extracted if o.aligned)

    registered = [c for o in registry.outcomes for c in canon.canonicalize_registered(o)]
    canonical_reported = [canon.canonicalize_reported(o, i) for i, o in enumerate(reported)]
    decisions = verdict.decide(
        registered, canonical_reported, embedder, suppress_missing=paper.abstract_only
    )
    return AuditResult(
        ids=ids,
        registry=registry,
        paper_source=paper.source,
        reported=reported,
        decisions=decisions,
        discrepant=verdict.is_discrepant(decisions),
        usage=usage,
    )
