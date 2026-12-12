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
                    "kind": {
                        "type": "string",
                        "enum": [
                            "endpoint",
                            "subgroup",
                            "safety_event",
                            "baseline",
                            "sensitivity",
                            "process",
                        ],
                    },
                    "quote": {"type": "string"},
                    "section": {"type": "string"},
                },
                "required": [
                    "measure",
                    "metric",
                    "timepoint_raw",
                    "reported_role",
                    "kind",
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

_PASS1_SECTIONS = {"abstract", "methods"}
_SKIPPED_SECTIONS = {"references", "bibliography"}


class ExtractionError(RuntimeError):
    """The LLM did not return schema-valid extraction twice in a row."""

    def __init__(self, message: str, usage: Usage | None = None) -> None:
        super().__init__(message)
        self.usage = usage or Usage()


def build_prompt(paper: Paper) -> str:
    return _build_prompt(paper, paper.sections, paper.tables)


def extract(paper: Paper, llm: LLMClient) -> tuple[tuple[AlignedOutcome, ...], Usage]:
    outcomes, usage = _extract_outcomes(build_prompt(paper), llm)
    return _dedupe_aligned(_align(paper, outcomes)), usage


def extract_two_pass(paper: Paper, llm: LLMClient) -> tuple[tuple[AlignedOutcome, ...], Usage]:
    """Recall fallback: abstract+methods, then everything else; offsets stay on the full paper."""
    first = tuple(s for s in paper.sections if s.name.lower() in _PASS1_SECTIONS)
    second = tuple(
        s
        for s in paper.sections
        if s.name.lower() not in _PASS1_SECTIONS and s.name.lower() not in _SKIPPED_SECTIONS
    )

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
        got, call_usage = _extract_outcomes(_build_prompt(paper, sections, tables), llm)
        outcomes.extend(got)
        usage = _add_usage(usage, call_usage)

    return _dedupe_aligned(_align(paper, outcomes)), usage


def _build_prompt(
    paper: Paper, sections: Sequence[PaperSection], tables: Sequence[str]
) -> str:
    lines = [
        "You extract reported trial outcomes from a clinical trial paper.",
        "",
        "List EVERY outcome THIS trial reports: primary, secondary, safety/adverse-event,",
        "exploratory or post-hoc, and outcomes reported only inside tables. Report only",
        "outcomes of this trial — ignore outcomes of other trials cited in the",
        "Introduction or Discussion.",
        "Do NOT extract baseline or demographic characteristics of the participants (for",
        "example age, sex, body weight, disease duration or baseline laboratory values in a",
        "baseline-characteristics table), eligibility criteria or screening values. Extract",
        "such a variable only when the paper measures it as an outcome of the trial, such",
        "as change in body weight from baseline to week 12.",
        "DO keep efficacy and safety endpoints, adverse events, and process measures the",
        'paper reports as results (e.g. "number of oocytes retrieved").',
        "List each distinct outcome once. When the same outcome appears in the abstract,",
        "the methods, the results and a table, report it once and quote its most explicit",
        "statement, preferring the methods or the results over a table row.",
        "For each outcome return an object with exactly these fields:",
        '- measure: the outcome name as reported, e.g. "all-cause mortality".',
        '- metric: what is reported for it, e.g. "proportion", "mean change from baseline",',
        '  "hazard ratio", "incidence rate", "score", "count", or "median time"; else null.',
        '- timepoint_raw: the timepoint exactly as written, e.g. "12 months"; else null.',
        "  When one outcome is reported at several timepoints, return one entry per timepoint.",
        '- reported_role: "primary" or "secondary" ONLY when the paper labels the outcome',
        '  that way; otherwise "unspecified".',
        '- kind: what the paper presents the item as. Use "endpoint" for an outcome the',
        '  paper declares or reports as a trial endpoint, including aggregate safety',
        '  endpoints such as "incidence of adverse events" or "serious adverse events".',
        '  Use "subgroup" for a result reported only for a subset of participants',
        '  (e.g. "in patients with PD-L1 expression >=1%", "by genotype").',
        '  Use "safety_event" for an individual adverse event term or a single',
        '  laboratory abnormality (e.g. "fatigue", "diarrhea", "grade 3 anemia"),',
        '  NOT for aggregate safety endpoints. Use "baseline" for a baseline or',
        '  demographic characteristic. Use "sensitivity" for a re-analysis of a',
        '  declared outcome in another population or with another method (per-protocol,',
        '  post hoc, multiple imputation, adjusted analyses, landmark subsets).',
        '  Use "process" for trial conduct or exposure measures that are not health',
        '  outcomes (e.g. dose delays, treatment duration, payments, transport).',
        "  When unsure, use \"endpoint\".",
        "- quote: ONE contiguous verbatim span of 15-300 characters (at least 3 words) copied exactly from",
        "  the paper text below — no ellipses, no paraphrase, no section headers or",
        "  labels like [RESULTS] or 'Table 1:'.",
        '- section: one of "abstract", "methods", "results", "discussion", "table", "other".',
        "",
        'Return only a JSON object of the form {"outcomes": [...]}.',
        "",
        f"Paper source: {paper.source}",
    ]
    body_sections = [s for s in sections if s.name.lower() not in _SKIPPED_SECTIONS]
    has_table_section = any(s.name.lower() == "table" for s in body_sections)
    for section in body_sections:
        lines.extend(["", f"[{section.name.upper()}]", section.text])
    if tables and not has_table_section:
        lines.extend(["", "[TABLES]"])
        for index, table in enumerate(tables, start=1):
            lines.extend([f"Table {index}:", table])
    if not body_sections and not tables:
        lines.extend(["", "[FULL TEXT]", paper.text])
    return "\n".join(lines).strip()


def _extract_outcomes(prompt: str, llm: LLMClient) -> tuple[list[ExtractedOutcome], Usage]:
    usage = Usage()
    last_error: Exception | None = None
    for attempt in range(2):
        attempt_prompt = prompt
        if attempt:
            attempt_prompt = (
                f"{prompt}\n\nYour previous reply was rejected: {last_error}. "
                "Return only valid JSON matching the required schema."
            )
        try:
            payload, call_usage = llm.complete_json(attempt_prompt, OUTCOME_SCHEMA)
            usage = _add_usage(usage, call_usage)
            return _validate_payload(payload), usage
        except (ValueError, KeyError, TypeError) as exc:
            usage = _add_usage(usage, getattr(exc, "usage", None) or Usage())
            last_error = exc
    raise ExtractionError(
        f"LLM returned schema-invalid extraction after 2 attempts: {last_error}", usage
    )


def _validate_payload(payload: Any) -> list[ExtractedOutcome]:
    if not isinstance(payload, dict):
        raise ValueError("extraction response was not a JSON object")
    items = payload.get("outcomes")
    if not isinstance(items, list):
        raise ValueError("extraction response had no outcomes list")
    outcomes = [ExtractedOutcome.model_validate(_blank_to_none(item)) for item in items]
    for outcome in outcomes:
        if not normalize_for_alignment(outcome.measure):
            raise ValueError("extraction outcome had a blank measure")
    return outcomes


def _blank_to_none(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    return {
        key: None
        if key in ("metric", "timepoint_raw")
        and isinstance(value, str)
        and not normalize_for_alignment(value)
        else value
        for key, value in item.items()
    }


def _align(paper: Paper, outcomes: Sequence[ExtractedOutcome]) -> list[AlignedOutcome]:
    paper_norm = normalize_for_alignment(paper.text)
    aligned: list[AlignedOutcome] = []
    for outcome in outcomes:
        score, start, end = align_quote(paper_norm, outcome.quote)
        aligned.append(
            AlignedOutcome(
                outcome=outcome, quote_score=score, quote_start=start, quote_end=end
            )
        )
    return aligned


def _dedupe_aligned(items: Sequence[AlignedOutcome]) -> tuple[AlignedOutcome, ...]:
    groups: dict[tuple[str, str], list[AlignedOutcome]] = {}
    for item in items:
        key = (
            normalize_for_alignment(item.outcome.measure),
            normalize_for_alignment(item.outcome.timepoint_raw or ""),
        )
        groups.setdefault(key, []).append(item)

    result: list[AlignedOutcome] = []
    for group in groups.values():
        ordered = sorted(group, key=_merge_preference, reverse=True)
        accepted: list[AlignedOutcome] = []
        for item in ordered:
            for index, candidate in enumerate(accepted):
                if _metrics_compatible(candidate, item):
                    accepted[index] = _merge_aligned(candidate, item)
                    break
            else:
                accepted.append(item)
        result.extend(accepted)
    return tuple(result)


def _merge_preference(item: AlignedOutcome) -> tuple[int, int, float]:
    outcome = item.outcome
    richness = int(outcome.metric is not None) + int(
        outcome.reported_role != "unspecified"
    )
    return (int(item.aligned), richness, item.quote_score)


def _metric_key(item: AlignedOutcome) -> str:
    return normalize_for_alignment(item.outcome.metric or "")


def _metrics_compatible(a: AlignedOutcome, b: AlignedOutcome) -> bool:
    ma, mb = _metric_key(a), _metric_key(b)
    return ma == mb or not ma or not mb


def _merge_aligned(keep: AlignedOutcome, other: AlignedOutcome) -> AlignedOutcome:
    outcome = keep.outcome
    merged = outcome.model_copy(
        update={
            "metric": outcome.metric if outcome.metric is not None else other.outcome.metric,
            "timepoint_raw": (
                outcome.timepoint_raw
                if outcome.timepoint_raw is not None
                else other.outcome.timepoint_raw
            ),
            "reported_role": (
                outcome.reported_role
                if outcome.reported_role != "unspecified"
                else other.outcome.reported_role
            ),
        }
    )
    return AlignedOutcome(
        outcome=merged,
        quote_score=keep.quote_score,
        quote_start=keep.quote_start,
        quote_end=keep.quote_end,
    )


def _add_usage(left: Usage, right: Usage | None) -> Usage:
    if right is None:
        return left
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

    with OpenAICompatibleClient() as llm:
        outcomes, usage = extract(paper, llm)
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
