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
    # Only quotes found in the paper feed the verdict; every extracted outcome stays in the result so the
    # alignment rate is measurable. `positions[j]` maps a verdict index back into `extracted`.
    positions = [i for i, o in enumerate(extracted) if o.aligned]

    registered = [c for o in registry.outcomes for c in canon.canonicalize_registered(o)]
    canonical_reported = [canon.canonicalize_reported(extracted[i], i) for i in positions]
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
