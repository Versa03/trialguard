"""Shared data contracts for every pipeline stage. Slices import from here; change only via the integrator."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RegisteredRole = Literal["primary", "secondary"]
ReportedRole = Literal["primary", "secondary", "unspecified"]
ReportedKind = Literal[
    "endpoint", "subgroup", "safety_event", "baseline", "sensitivity", "process"
]
PaperSource = Literal["oa_xml", "author_manuscript", "pdf", "abstract_only"]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DriftFlag(StrEnum):
    REGISTERED_AFTER_COMPLETION = "REGISTERED_AFTER_COMPLETION"
    REGISTRY_UPDATED_AFTER_PUBLICATION = "REGISTRY_UPDATED_AFTER_PUBLICATION"


class ResolvedIds(Frozen):
    nct_id: str
    pmid: str | None = None
    pmcid: str | None = None
    doi: str | None = None
    publication_date: date | None = None


class RegisteredOutcome(Frozen):
    id: str  # "P1", "S3": role initial + 1-based index within its CT.gov list
    role: RegisteredRole
    measure: str
    description: str = ""
    time_frame: str = ""


class RegistryRecord(Frozen):
    nct_id: str
    title: str
    outcomes: tuple[RegisteredOutcome, ...]
    first_posted: date | None = None
    primary_completion: date | None = None
    last_update_posted: date | None = None
    pmids: tuple[str, ...] = ()
    drift_flags: tuple[DriftFlag, ...] = ()


class PaperSection(Frozen):
    name: str  # "abstract", "methods", "results", "discussion", "table", "other"
    text: str


class Paper(Frozen):
    source: PaperSource
    text: str  # full concatenated text; quote offsets index into normalize_for_alignment(text)
    sections: tuple[PaperSection, ...]
    tables: tuple[str, ...] = ()  # each table as Markdown rows

    @property
    def abstract_only(self) -> bool:
        return self.source == "abstract_only"


class ExtractedOutcome(Frozen):
    """FR-4 LLM output, one per reported outcome. The LLM never sees the registry."""

    measure: str
    metric: str | None = None
    timepoint_raw: str | None = None
    reported_role: ReportedRole = "unspecified"
    kind: ReportedKind = "endpoint"
    quote: str
    section: str


class AlignedOutcome(Frozen):
    outcome: ExtractedOutcome
    quote_score: float  # rapidfuzz partial-ratio, 0..100
    quote_start: int | None = None
    quote_end: int | None = None

    @property
    def aligned(self) -> bool:
        return self.quote_score >= 92 and self.quote_start is not None


class MetricClass(StrEnum):
    BINARY = "binary"  # proportion, rate, risk, odds, incidence
    CONTINUOUS = "continuous"  # mean, change from baseline, score
    TIME_TO_EVENT = "time_to_event"  # hazard, survival, time to
    COUNT = "count"
    UNKNOWN = "unknown"


class CanonicalOutcome(Frozen):
    """FR-5 output. Registry entries with N timepoints become N items sharing `source_id`."""

    source_id: str  # RegisteredOutcome.id, or "R<index>" for reported outcomes
    side: Literal["registered", "reported"]
    role: ReportedRole
    raw: str
    text: str  # lowercased, acronyms expanded, punctuation stripped
    tokens: frozenset[str]
    metric_class: MetricClass = MetricClass.UNKNOWN
    timepoint_days: int | None = None
    is_composite: bool = False
    components: frozenset[str] = frozenset()  # canonical component texts when is_composite
    kind: ReportedKind = "endpoint"  # what the paper presents the reported outcome as
    time_frame: str = ""  # registered outcomes only: the registry's time frame text, as written
    # `text` with the analysis annotation removed ("(Friedman comparison across groups)"), acronyms expanded, "/" kept
    # as a word. Only restatement comparison reads it; empty means "same as text".
    restatement_text: str = ""


class Category(StrEnum):
    MATCHED_EXACT = "MATCHED_EXACT"
    PRIMARY_DEMOTED = "PRIMARY_DEMOTED"
    SECONDARY_PROMOTED = "SECONDARY_PROMOTED"
    TIMEPOINT_CHANGED = "TIMEPOINT_CHANGED"
    METRIC_CHANGED = "METRIC_CHANGED"
    MISSING_PRIMARY = "MISSING_PRIMARY"
    MISSING_SECONDARY = "MISSING_SECONDARY"
    NEW_PRIMARY = "NEW_PRIMARY"
    NEW_SECONDARY = "NEW_SECONDARY"
    REPORTED_NON_ENDPOINT = "REPORTED_NON_ENDPOINT"
    # A registered baseline descriptor (age, height...) that the paper presents only in its baseline table. Never major.
    BASELINE_CHARACTERISTIC = "BASELINE_CHARACTERISTIC"
    # One of several registered outcomes that differ only by an arm label ("Time-trials (Sham Group)") while a sibling
    # arm of the same measure is matched: the paper reports the measure once for all arms. Never major.
    REPORTED_FOR_ALL_ARMS = "REPORTED_FOR_ALL_ARMS"


class ScoreTrace(Frozen):
    lexical_f1: float
    cosine: float
    base: float
    timepoint_bonus: float
    metric_bonus: float
    role_bonus: float
    total: float
    vetoed_by: str | None = None


class Decision(Frozen):
    category: Category
    major: bool
    registered_id: str | None = None
    reported_index: int | None = None
    trace: ScoreTrace | None = None
    absorbed: tuple[int, ...] = ()  # reported indices this decision explains (extra timepoints or restatements)


class Usage(Frozen):
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0


class AuditResult(Frozen):
    ids: ResolvedIds
    registry: RegistryRecord
    paper_source: PaperSource
    reported: tuple[AlignedOutcome, ...]
    decisions: tuple[Decision, ...]
    discrepant: bool
    usage: Usage = Field(default_factory=Usage)
