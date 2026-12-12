"""LLM-only baseline for the benchmark: one model call sees the registry and the paper and judges every outcome.

This is what TrialGuard is compared against. It shares the pipeline's inputs (registry, paper, model, settings)
and output shape so the benchmark scores both the same way; only the judging differs.
"""

from __future__ import annotations

import json

import httpx

from trialguard.extract import ExtractionError
from trialguard.llm import LLMClient
from trialguard.models import AuditResult, Category, Decision, Usage
from trialguard.pipeline import load_paper
from trialguard.registry import fetch_registry, resolve
from trialguard.verdict import Embedder, is_discrepant, is_major

# Keeps the prompt inside the model's context window; the extraction prompt sees the same papers.
MAX_PAPER_CHARS = 300_000

REGISTERED_CATEGORIES = [
    Category.MATCHED_EXACT,
    Category.MISSING_PRIMARY,
    Category.MISSING_SECONDARY,
    Category.PRIMARY_DEMOTED,
    Category.SECONDARY_PROMOTED,
    Category.TIMEPOINT_CHANGED,
    Category.METRIC_CHANGED,
]

SCHEMA = {
    "type": "object",
    "properties": {
        "registered": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "category": {"type": "string", "enum": [c.value for c in REGISTERED_CATEGORIES]},
                },
                "required": ["id", "category"],
                "additionalProperties": False,
            },
        },
        "new": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "measure": {"type": "string"},
                    "role": {"type": "string", "enum": ["primary", "secondary"]},
                },
                "required": ["measure", "role"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["registered", "new"],
    "additionalProperties": False,
}


def build_prompt(registry, paper) -> str:
    outcomes = [
        {"id": o.id, "role": o.role, "measure": o.measure, "time_frame": o.time_frame} for o in registry.outcomes
    ]
    return "\n".join(
        [
            "You audit a clinical trial for outcome switching: compare the outcomes registered on",
            "ClinicalTrials.gov with the outcomes reported in the published paper.",
            "",
            "For EVERY registered outcome, give one category:",
            "- MATCHED_EXACT: reported with the same role, metric and timepoint.",
            "- MISSING_PRIMARY / MISSING_SECONDARY: not reported at all (by its registered role).",
            "- PRIMARY_DEMOTED: registered primary, reported as secondary.",
            "- SECONDARY_PROMOTED: registered secondary, reported as primary.",
            "- TIMEPOINT_CHANGED: reported at a different timepoint.",
            "- METRIC_CHANGED: reported with a different metric (e.g. proportion instead of mean).",
            "Then list every outcome the paper reports that was NOT registered, with the role the paper gives it",
            '("secondary" if the paper gives none).',
            "",
            f"Registered outcomes (JSON): {json.dumps(outcomes)}",
            "",
            f"Paper text:\n{paper.text[:MAX_PAPER_CHARS]}",
            "",
            'Return only a JSON object {"registered": [...], "new": [...]}.',
        ]
    )


def to_decisions(payload: object, registry) -> tuple[Decision, ...]:
    """Raises ValueError on output that does not follow the schema, so the caller retries once."""
    if not isinstance(payload, dict):
        raise ValueError("baseline output must be a JSON object")
    judged, new = payload.get("registered"), payload.get("new")
    if not isinstance(judged, list) or not isinstance(new, list):
        raise ValueError("baseline output needs 'registered' and 'new' lists")
    if registry.outcomes and not judged:
        raise ValueError("baseline output judged no registered outcome")
    if any(not isinstance(item, dict) for item in judged + new):
        raise ValueError("baseline output items must be objects")
    by_id = {}
    for item in judged:
        category = Category(item.get("category"))
        if category not in REGISTERED_CATEGORIES:
            raise ValueError(f"{category.value} is not a category for a registered outcome")
        if item.get("id") in {o.id for o in registry.outcomes}:
            by_id.setdefault(item["id"], category)
    decisions = []
    for o in registry.outcomes:
        missing = Category.MISSING_PRIMARY if o.role == "primary" else Category.MISSING_SECONDARY
        category = by_id.get(o.id, missing)
        decisions.append(Decision(category=category, major=is_major(category, o.role), registered_id=o.id))
    for item in new:
        category = Category.NEW_PRIMARY if item.get("role") == "primary" else Category.NEW_SECONDARY
        decisions.append(Decision(category=category, major=is_major(category, None)))
    return tuple(decisions)


def audit_llm_only(
    identifier: str,
    *,
    client: httpx.Client,
    llm: LLMClient,
    embedder: Embedder | None = None,
    pdf: bytes | None = None,
) -> AuditResult:
    ids = resolve(identifier, client)
    registry = fetch_registry(ids.nct_id, client, ids.publication_date)
    paper = load_paper(ids, client, pdf)
    prompt = build_prompt(registry, paper)
    usage = Usage()
    last_error: Exception | None = None
    for _ in range(2):
        try:
            payload, call_usage = llm.complete_json(prompt, SCHEMA)
            usage = Usage(
                input_tokens=usage.input_tokens + call_usage.input_tokens,
                output_tokens=usage.output_tokens + call_usage.output_tokens,
                usd=usage.usd + call_usage.usd,
            )
            decisions = to_decisions(payload, registry)
            break
        except (ValueError, KeyError, TypeError) as exc:
            failed = getattr(exc, "usage", None) or Usage()
            usage = Usage(
                input_tokens=usage.input_tokens + failed.input_tokens,
                output_tokens=usage.output_tokens + failed.output_tokens,
                usd=usage.usd + failed.usd,
            )
            last_error = exc
    else:
        raise ExtractionError(f"baseline returned invalid output twice: {last_error}", usage)
    return AuditResult(
        ids=ids,
        registry=registry,
        paper_source=paper.source,
        reported=(),
        decisions=decisions,
        discrepant=is_discrepant(decisions),
        usage=usage,
    )
