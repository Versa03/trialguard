"""End-to-end audit: identifier -> registry + paper -> blind extraction -> deterministic verdict."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import httpx

from trialguard import canon, descriptors, verdict
from trialguard.consensus import consensus
from trialguard.extract import extract
from trialguard.llm import LLMClient
from trialguard.models import AlignedOutcome, AuditResult, Paper, Usage
from trialguard.paper import abstract_only, fetch_abstract, fetch_oa_paper, parse_pdf
from trialguard.registry import fetch_registry, resolve
from trialguard.verdict import Embedder

DEFAULT_EXTRACT_SAMPLES = 3


class PaperUnavailable(Exception):
    """No open-access full text, uploaded PDF, or abstract could be found for the trial's paper."""


def _extract_samples() -> int:
    raw = os.getenv("TRIALGUARD_EXTRACT_SAMPLES", "").strip()
    if not raw:
        return DEFAULT_EXTRACT_SAMPLES
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_EXTRACT_SAMPLES
    return value if value >= 1 else DEFAULT_EXTRACT_SAMPLES


def _add_usage(left: Usage, right: Usage) -> Usage:
    return Usage(
        input_tokens=left.input_tokens + right.input_tokens,
        output_tokens=left.output_tokens + right.output_tokens,
        usd=left.usd + right.usd,
    )


def _extract_consensus(
    paper: Paper, llm: LLMClient
) -> tuple[tuple[AlignedOutcome, ...], Usage]:
    samples_count = _extract_samples()
    if samples_count == 1:
        return extract(paper, llm)

    with ThreadPoolExecutor(max_workers=samples_count) as pool:
        futures = [pool.submit(extract, paper, llm) for _ in range(samples_count)]

    samples: list[list[AlignedOutcome]] = []
    usage = Usage()
    first_error: Exception | None = None
    for future in futures:
        try:
            extracted, sample_usage = future.result()
        except Exception as exc:
            if first_error is None:
                first_error = exc
            usage = _add_usage(usage, getattr(exc, "usage", None) or Usage())
            continue
        samples.append(list(extracted))
        usage = _add_usage(usage, sample_usage)

    if len(samples) < 2:
        if first_error is not None:
            first_error.usage = usage
            raise first_error
        raise RuntimeError("no extraction sample completed")
    return consensus(samples), usage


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

    extracted, usage = _extract_consensus(paper, llm)
    # Only quotes found in the paper feed the verdict; every extracted outcome stays in the result so the
    # alignment rate is measurable. `positions[j]` maps a verdict index back into `extracted`.
    positions = [i for i, o in enumerate(extracted) if o.aligned]

    acronym_definitions = canon.registry_acronym_definitions(registry.outcomes)
    registered = [
        c
        for o in registry.outcomes
        for c in canon.canonicalize_registered(o, acronym_definitions=acronym_definitions)
    ]
    canonical_reported = [
        canon.canonicalize_reported(extracted[i], i, acronym_definitions=acronym_definitions)
        for i in positions
    ]
    decisions = tuple(
        d.model_copy(
            update={
                "reported_index": None if d.reported_index is None else positions[d.reported_index],
                "absorbed": tuple(positions[j] for j in d.absorbed),
            }
        )
        for d in verdict.decide(
            registered, canonical_reported, embedder, suppress_missing=paper.abstract_only,
            baseline_reported=descriptors.reported_as_baseline(registry.outcomes, paper),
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
