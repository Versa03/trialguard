"""Blind outcome extraction from a paper plus deterministic quote alignment (FR-4).

The prompt only ever contains the parsed paper. Registry data is not accepted here.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from .llm import LLMClient, OpenAICompatibleClient
from .models import AlignedOutcome, ExtractedOutcome, Paper, PaperSection, Usage
from .textnorm import align_quote, normalize_for_alignment

OUTCOME_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "outcomes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "measure": {"type": "string"},
                    "metric": {"type": ["string", "null"]},
                    "timepoint_raw": {"type": ["string", "null"]},
                    "reported_role": {
                        "type": "string",
                        "enum": ["primary", "secondary", "unspecified"],
                    },
                    "quote": {"type": "string"},
                    "section": {"type": "string"},
                },
                "required": [
                    "measure",
                    "metric",
                    "timepoint_raw",
                    "reported_role",
                    "quote",
                    "section",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["outcomes"],
    "additionalProperties": False,
}


class ExtractionError(RuntimeError):
    """The LLM did not return schema-valid extraction twice in a row."""


def build_prompt(paper: Paper) -> str:
    return _build_prompt(paper.source, paper.sections, paper.tables)


def extract(paper: Paper, llm: LLMClient) -> tuple[tuple[AlignedOutcome, ...], Usage]:
    outcomes, usage = _extract_outcomes(build_prompt(paper), llm)
    return _align(paper, _dedupe_exact(outcomes)), usage


def extract_two_pass(paper: Paper, llm: LLMClient) -> tuple[tuple[AlignedOutcome, ...], Usage]:
    """Recall fallback: abstract+methods, then results+tables; offsets stay on the full paper."""
    first = tuple(s for s in paper.sections if s.name.lower() in {"abstract", "methods"})
    second = tuple(s for s in paper.sections if s.name.lower() in {"results", "discussion"})

    passes: list[tuple[Sequence[PaperSection], Sequence[str]]] = []
    if first:
        passes.append((first, ()))
    if second or paper.tables:
        passes.append((second, paper.tables))
    if not passes:
        passes.append((paper.sections, paper.tables))

    outcomes: list[ExtractedOutcome] = []
    usage = Usage()
    for sections, tables in passes:
        got, call_usage = _extract_outcomes(_build_prompt(paper.source, sections, tables), llm)
        outcomes.extend(got)
        usage = _add_usage(usage, call_usage)

    return _align(paper, _dedupe_by_measure_timepoint(outcomes)), usage


def _build_prompt(source: str, sections: Sequence[PaperSection], tables: Sequence[str]) -> str:
    lines = [
        "You extract reported trial outcomes from a clinical trial paper.",
        "",
        "List EVERY outcome the paper reports: primary, secondary, and any other reported outcome.",
        "For each outcome return an object with exactly these fields:",
        '- measure: the outcome name as reported, e.g. "all-cause mortality".',
        '- metric: the effect metric if stated, e.g. "hazard ratio" or "mean difference"; else null.',
        '- timepoint_raw: the timepoint exactly as written, e.g. "12 months"; else null.',
        '- reported_role: "primary" or "secondary" ONLY when the paper labels the outcome that way; otherwise "unspecified".',
        "- quote: a verbatim fragment of at most 300 characters copied exactly from the paper text below.",
        '- section: where it was reported, e.g. "abstract", "methods", "results".',
        "",
        'Return only a JSON object of the form {"outcomes": [...]}.',
        "",
        f"Paper source: {source}",
    ]
    for section in sections:
        lines.extend(["", f"[{section.name.upper()}]", section.text])
    if tables:
        lines.extend(["", "[TABLES]"])
        for index, table in enumerate(tables, start=1):
            lines.extend([f"Table {index}:", table])
    return "\n".join(lines).strip()


def _extract_outcomes(prompt: str, llm: LLMClient) -> tuple[list[ExtractedOutcome], Usage]:
    usage = Usage()
    last_error: Exception | None = None
    for _ in range(2):
        try:
            payload, call_usage = llm.complete_json(prompt, OUTCOME_SCHEMA)
            usage = _add_usage(usage, call_usage)
            return _validate_payload(payload), usage
        except (ValueError, KeyError, TypeError) as exc:
            last_error = exc
    raise ExtractionError(
        f"LLM returned schema-invalid extraction after 2 attempts: {last_error}"
    )


def _validate_payload(payload: Any) -> list[ExtractedOutcome]:
    if not isinstance(payload, dict):
        raise ValueError("extraction response was not a JSON object")
    items = payload.get("outcomes")
    if not isinstance(items, list):
        raise ValueError("extraction response had no outcomes list")
    return [ExtractedOutcome.model_validate(item) for item in items]


def _align(paper: Paper, outcomes: Sequence[ExtractedOutcome]) -> tuple[AlignedOutcome, ...]:
    paper_norm = normalize_for_alignment(paper.text)
    aligned: list[AlignedOutcome] = []
    for outcome in outcomes:
        score, start, end = align_quote(paper_norm, outcome.quote)
        aligned.append(
            AlignedOutcome(
                outcome=outcome, quote_score=score, quote_start=start, quote_end=end
            )
        )
    return tuple(aligned)


def _dedupe_exact(outcomes: Sequence[ExtractedOutcome]) -> list[ExtractedOutcome]:
    seen: set[ExtractedOutcome] = set()
    deduped: list[ExtractedOutcome] = []
    for outcome in outcomes:
        if outcome in seen:
            continue
        seen.add(outcome)
        deduped.append(outcome)
    return deduped


def _dedupe_by_measure_timepoint(
    outcomes: Sequence[ExtractedOutcome],
) -> list[ExtractedOutcome]:
    seen: set[tuple[str, str]] = set()
    deduped: list[ExtractedOutcome] = []
    for outcome in outcomes:
        key = (
            normalize_for_alignment(outcome.measure),
            normalize_for_alignment(outcome.timepoint_raw or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(outcome)
    return deduped


def _add_usage(left: Usage, right: Usage) -> Usage:
    return Usage(
        input_tokens=left.input_tokens + right.input_tokens,
        output_tokens=left.output_tokens + right.output_tokens,
        usd=left.usd + right.usd,
    )


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import sys

    import httpx

    from .paper import fetch_oa_paper

    parser = argparse.ArgumentParser(description="Extract reported outcomes from a paper.")
    parser.add_argument("pmcid", help="PubMed Central ID, e.g. PMC1234567")
    args = parser.parse_args(argv)

    with httpx.Client(timeout=120.0) as http:
        paper = fetch_oa_paper(args.pmcid, http)
    if paper is None:
        print(f"No open-access full text for {args.pmcid}", file=sys.stderr)
        return 1

    outcomes, usage = extract(paper, OpenAICompatibleClient())
    print(
        json.dumps(
            {
                "outcomes": [outcome.model_dump() for outcome in outcomes],
                "usage": usage.model_dump(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
