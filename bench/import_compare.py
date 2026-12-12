"""Build TrialGuard's gold set from COMPare's public per-trial assessment sheets.

COMPare (compare-trials.org, Goldacre B. et al., Trials 2019;20:118) labels each
registered outcome as correctly reported in the main results table, reported
elsewhere in the paper, not reported, or insufficiently pre-specified. TrialGuard's
gold set needs one category per ClinicalTrials.gov outcome, so this module:

1. parses each assessment sheet (the header wording varies across 2015-era sheets),
2. fetches the trial's registered outcomes from CT.gov,
3. maps every pre-specified COMPare row to one registered outcome of the same role
   with a deterministic canonical-token similarity score,
4. labels a registered outcome REPORTED if any mapped row (timepoint) was reported,
   else MISSING_PRIMARY / MISSING_SECONDARY, and
5. pins the DOI of the paper COMPare actually assessed (the resolver's CT.gov
   RESULT reference is often a later follow-up).

``mapping.csv`` records every mapping so a human can spot-check it. Rows below the
threshold stay unmapped and are listed too.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import httpx

if __package__ in (None, ""):  # allow `uv run python bench/import_compare.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.make_template import (
    OUTCOMES_HEADER,
    TRIALS_HEADER,
    fetch_study,
    parse_ctgov_study,
)
from trialguard import canon
from trialguard.paper import fetch_oa_paper
from trialguard.verdict import timepoints_agree

TOOL_UA = "TrialGuard/0.1 (research tool)"
EUROPEPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
CROSSREF_WORKS = "https://api.crossref.org/works"
TIMEOUT = 60.0
MAPPING_THRESHOLD = 0.50
MAPPING_FILENAME = "mapping.csv"
ID_CACHE_FILENAME = "id_cache.json"
RETRY_ATTEMPTS = 3
# COMPare writes a few titles/links that no DOI lookup can match. A pinned DOI keeps
# the paper attached (and therefore citable) instead of failing silently.
PINNED_DOIS = {
    # Master sheet title is misspelled ("...Respiratory FailureA Randomized...") and
    # the link is a non-DOI JAMA articleid URL; this is the JAMA RCT COMPare assessed
    # (PMID 26444879), confirmed by trialguard.registry.resolve("NCT01915719").
    "NCT01915719": "10.1001/jama.2015.12402",
}
MAPPING_HEADER = (
    "study",
    "nct_id",
    "role",
    "compare_text",
    "status",
    "registered_id",
    "registered_measure",
    "score",
)

ROLE_PREFIX = {"primary": "P", "secondary": "S"}
_NCT = re.compile(r"NCT\d{8}", re.I)
_DOI = re.compile(r"10\.\d{4,9}/[^\s\"'<>#?&]+", re.I)
# Elsevier PII -> DOI is a fixed transform: 10.1016/S0140-6736(15)00471-7.
_PII = re.compile(r"(?:PII)?[Ss](\d{4})-?(\d{4})[\(]?(\d{2})[\)]?(\d{5})-?([\dXx])")
_BMJ_ID = re.compile(r"bmj\.(h\d+)", re.I)
_MONTHS = {
    name: index
    for index, names in enumerate(
        (
            ("jan", "january"),
            ("feb", "february"),
            ("mar", "march"),
            ("apr", "april"),
            ("may",),
            ("jun", "june"),
            ("jul", "july"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october"),
            ("nov", "november"),
            ("dec", "december"),
        ),
        start=1,
    )
    for name in names
}

_BRACKET = re.compile(r"\[[^\]]*\]")
# Only parentheses that actually carry a time value are time frames; "(Symptom
# Free Days)" is part of the outcome name, not a parenthesis to drop.
_PAREN_TIME = re.compile(
    r"\([^)]*(?:\d+(?:\.\d+)?\s*(?:hours?|days?|weeks?|months?|years?)"
    r"|(?:hours?|days?|weeks?|months?|years?)\s*\d"
    r"|follow[\s-]?up|time[\s-]?point|baseline)[^)]*\)",
    re.I,
)
_TRAILING_TIME = re.compile(
    r"\s+(?:at|after|by|until|through|over|up\s+to)\s+(?:the\s+)?"
    r"(?:end\s+of\s+[^.;,]*|follow[\s-]?up|baseline|"
    r"\d+(?:\.\d+)?\s*(?:hours?|days?|weeks?|months?|years?))"
    r"(?:\s*(?:post[\s-]?procedure|after\s+[^.;,]*))?"
    r"(?:\s*(?:and|or|,)\s*(?:at\s+)?\d+(?:\.\d+)?\s*(?:hours?|days?|weeks?|months?|years?))*"
    r"\b[^.;]*$",
    re.I,
)
# A bare trailing "<n> <unit>" ("Overall survival 24 months") is a timepoint, not
# part of the outcome name.
_TRAILING_BARE_TIME = re.compile(
    r"\s+\d+(?:\.\d+)?\s*(?:hours?|days?|weeks?|months?|years?)\s*$",
    re.I,
)
# Time frames that describe an analysis boundary rather than a study timepoint:
# a row assessed at "24 months" must not be vetoed against a paper/registry that
# reports an event count or a data cutoff ("approximately 29 months").
_CUTOFF_TIME = re.compile(
    r"\b(?:approximately|approx\.?|up\s+to|cut[\s-]?off|data\s+cut|interim|"
    r"event[\s-]driven|end\s+of\s+(?:the\s+)?study|deaths?|analysis)\b",
    re.I,
)
# COMPare writes "at one year of age"; the registry often uses digits, so parse
# spelled-out counts before feeding the timepoint parser.
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
_NUMBER_WORD_TIME = re.compile(
    r"\b(" + "|".join(_NUMBER_WORDS) + r")\b"
    r"(?=\s+(?:hours?|days?|weeks?|months?|years?)\b)",
    re.I,
)
# Study periods ("Part 2", "Phase II") disambiguate otherwise identical outcomes.
_PERIOD = re.compile(r"\b(part|phase)\s*(1|2|3|4|i{1,3}|iv)\b", re.I)
_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4}
_WHITESPACE = re.compile(r"\s+")


@dataclass
class CompareRow:
    text: str
    role: str  # "primary" | "secondary" | "novel"
    # "reported" | "missing" | "insufficient" | "unmarked" | "removed"
    status: str = ""
    added: bool = False  # novel outcome silently added


@dataclass
class CompareSheet:
    study: str
    registry_id: str
    trial_link: str
    title: str
    journal: str
    publication_date: str
    rows: list[CompareRow] = field(default_factory=list)
    novel_added: int = 0


@dataclass
class MappedRow:
    study: str
    nct_id: str
    text: str
    role: str
    status: str
    registered_id: str
    registered_measure: str
    score: float


@dataclass
class ImportReport:
    trials: list[str] = field(default_factory=list)
    pinned: list[str] = field(default_factory=list)
    unresolved_papers: list[str] = field(default_factory=list)
    open_access: list[str] = field(default_factory=list)
    mapped: int = 0
    unmapped: int = 0
    labels: dict[str, int] = field(default_factory=dict)
    skipped: list[tuple[str, str, str]] = field(default_factory=list)
    low_scores: list[MappedRow] = field(default_factory=list)


# --- assessment sheets ---------------------------------------------------


_DASHES = re.compile(r"[\u2010-\u2015\u2212]")


def _norm_header(value: str) -> str:
    """Lower-case and collapse spaces, treating every dash as a space.

    COMPare's 2015-era sheets spell the same column with and without hyphens
    (``Not declared as non-pre-specified`` vs ``non prespecified``), so matching
    happens on a hyphen-free, space-collapsed key.
    """
    text = (value or "").replace("\xa0", " ")
    text = _DASHES.sub("-", text).replace("-", " ")
    return _WHITESPACE.sub(" ", text.strip().lower())


def classify_status(header: str) -> str | None:
    """Map one COMPare status column header to a stable key.

    Wording drifted across sheets: ``table``/``tables``, ``elsewhere`` misspelled
    ``elswhere``, and four names for the insufficiently-pre-specified column.
    """
    head = _norm_header(header)
    if not head:
        return None
    if (
        "not declared as non prespecified" in head
        or "not declared as non pre specified" in head
        or "not reported as non pre specified" in head
        or "not reported as not pre specified" in head
        or head == "not reported"
    ):
        return "novel_missing"
    if "non pre specified" in head or "non prespecified" in head:
        return "novel_correct"
    if (
        "insufficient" in head
        or "not sufficiently pre specified" in head
        or "not properly pre specified" in head
    ):
        return "insufficient"
    if "incorrectly reported" in head:
        return "incorrect"
    if "elsewhere" in head or "elswhere" in head:
        return "elsewhere"
    if "not reported in journal" in head:
        return "not_reported"
    if "correctly reported" in head:
        return "main"
    return None


def _is_yes(value: str) -> bool:
    return _norm_header(value) in ("yes", "y", "true", "1", "x")


def _row_status(marks: dict[str, str]) -> str:
    # Sheets often tick "insufficiently pre-specified" *as well as* the reporting
    # status (e.g. NCT01668784's overall survival: main table Yes + insufficient Yes).
    # The reporting status is still a label; only a row whose sole mark is
    # "insufficient" is unclassifiable and ignored.
    if any(_is_yes(marks.get(key, "")) for key in ("main", "incorrect", "elsewhere")):
        return "reported"
    if _is_yes(marks.get("not_reported", "")):
        return "missing"
    if _is_yes(marks.get("insufficient", "")):
        return "insufficient"
    return "unmarked"


def _novel_added(marks: dict[str, str]) -> bool:
    if _is_yes(marks.get("novel_missing", "")):
        return True
    return _norm_header(marks.get("novel_correct", "")) == "no"


def _removed_from_analysis(row: list[str]) -> bool:
    """COMPare flags a row as excluded in whichever cell carries the note."""
    return any("removed from analysis" in _norm_header(cell) for cell in row)


def parse_sheet(text: str, study: str = "") -> CompareSheet:
    """Parse one assessment sheet's CSV text.

    The first block (``Trial Info``) holds ``Registry ID`` and ``Trial Link``. Rows
    below a "Prespecified Primary Outcome" / "Prespecified Secondary Outcome" /
    "Non-prespecified outcome" header are outcomes, numbered 1..N in column A.
    """
    rows = list(_csv_rows(text))
    info: dict[str, str] = {}
    for row in rows:
        if not row or not row[0].strip():
            continue
        key = _norm_header(row[0])
        if key.startswith(("prespecified", "non-prespecified", "non prespecified", "novel")):
            break
        if len(row) > 1 and (key not in info or not info[key]):
            info[key] = row[1].strip()

    sheet = CompareSheet(
        study=study,
        registry_id=_WHITESPACE.sub(" ", info.get("registry id", "")).strip(),
        trial_link=info.get("trial link", ""),
        title=info.get("trial title", ""),
        journal=info.get("journal name", ""),
        publication_date=info.get("publication date", ""),
    )
    section: str | None = None
    header: list[str] = []
    for row in rows:
        if not row:
            continue
        head = _norm_header(row[0])
        if head.startswith("prespecified primary"):
            section, header = "primary", row
            continue
        if head.startswith("prespecified secondary"):
            section, header = "secondary", row
            continue
        if head.startswith(("non-prespecified", "non prespecified", "novel")):
            section, header = "novel", row
            continue
        if section is None or not re.fullmatch(r"\d+", row[0].strip()):
            continue
        if len(row) < 2 or not row[1].strip():
            continue
        marks: dict[str, str] = {}
        for index in range(2, len(row)):
            if index >= len(header):
                continue
            key = classify_status(header[index])
            if key and row[index].strip():
                marks[key] = row[index].strip()
        removed = _removed_from_analysis(row)
        if section == "novel":
            added = _novel_added(marks)
            sheet.rows.append(CompareRow(text=row[1].strip(), role="novel", added=added))
            sheet.novel_added += int(added)
        else:
            sheet.rows.append(
                CompareRow(
                    text=row[1].strip(),
                    role=section,
                    status="removed" if removed else _row_status(marks),
                )
            )
    sheet.novel_added = sum(1 for row in sheet.rows if row.role == "novel" and row.added)
    return sheet


def _csv_rows(text: str) -> Iterable[list[str]]:
    import csv
    import io

    yield from csv.reader(io.StringIO(text))


# --- text similarity -----------------------------------------------------


def strip_timepoints(text: str) -> str:
    """Drop bracketed/parenthetical time frames and trailing "at <timepoint>" clauses."""
    cleaned = _BRACKET.sub(" ", text or "")
    cleaned = _PAREN_TIME.sub(" ", cleaned)
    cleaned = _TRAILING_TIME.sub("", cleaned)
    cleaned = _TRAILING_BARE_TIME.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.rstrip(" .,;:")


def _row_variants(text: str) -> list[str]:
    """Representations of a COMPare measure to score against.

    Sheets are ``<measure> [ Time Frame: ... ] <optional text>``. Sometimes the
    bracket is followed by a definition that just restates the measure, and
    sometimes it carries the real outcome ("Efficacy... [12 weeks] The proportion
    of patients with SVR12..."). Score the full text and also the head before the
    first bracket, so neither layout is penalised.
    """
    variants = [text or ""]
    if "[" in (text or ""):
        head = text.split("[", 1)[0].strip()
        if head and head != (text or "").strip():
            variants.append(head)
    return variants


# "Number of participants with..." framing is shared by nearly every registered
# outcome, so it must not lift an otherwise weak match over the threshold.
# "cause"/"due" are causal boilerplate: without them "Death due to cardiovascular
# causes" shares "cause mortality" with "All-cause Mortality" and maps to it.
_FRAMING_TOKENS = frozenset(
    {
        "patient",
        "participant",
        "subject",
        "proportion",
        "percentage",
        "percent",
        "number",
        "count",
        "cause",
        "due",
        "outcome",
        "report",
        "reported",
    }
)
# One side is routinely a verbose restatement of the other, but containment is only
# allowed to lift a score when the shorter side is (almost) entirely covered. A
# short COMPare row that is merely a subset of a longer, more specific CT.gov
# outcome ("Incident CKD" vs "CKD participants with 50% eGFR decline") is a
# different outcome, not a restatement.
_CONTAINMENT_FLOOR = 0.80

_SVR_PHRASE = re.compile(r"\bsustained\s+virolog(?:ic|ical)\s+responses?\b", re.I)
_SVR_NUMBER = re.compile(r"\bsvr\s*[- ]?(\d{1,2})\b", re.I)
_SVR_WEEKS = re.compile(r"\bsvr\s+(?:at\s+)?(\d{1,2})\s*(?:weeks?|wks?)\b", re.I)


# Abbreviations that both the sheets and CT.gov spell out differently.
_AUC_PHRASE = re.compile(r"\bauc\s*\(?0\)?\s*[- ]?\s*t?\b|\bauc\b", re.I)
_WHO_PHRASE = re.compile(r"\bworld\s+health\s+organi[sz]ation\b", re.I)


def _normalise_abbreviations(text: str) -> str:
    """Expand abbreviations that CT.gov spells out, so the concepts match."""
    text = _normalise_svr(text)
    text = _AUC_PHRASE.sub("area under curve", text)
    return _WHO_PHRASE.sub("WHO", text)


def _normalise_svr(text: str) -> str:
    """SVR is the abbreviation the papers and CT.gov both use; expand to it."""
    return _SVR_PHRASE.sub("SVR", text or "")


def _svr_numbers(text: str) -> set[int]:
    text = _BRACKET.sub(" ", _normalise_svr(text or ""))
    numbers = {int(match.group(1)) for match in _SVR_NUMBER.finditer(text)}
    numbers.update(int(match.group(1)) for match in _SVR_WEEKS.finditer(text))
    return numbers


def _tokens(text: str) -> frozenset[str]:
    cleaned = _normalise_abbreviations(strip_timepoints(text))
    tokens = set(canon._tokens(canon._canonical_text(cleaned)))
    # strip_timepoints drops the trailing "(SVR4)" / "(SVR12)" clause; the
    # timepoint abbreviation is a real, discriminating token.
    tokens.update(f"svr{number}" for number in _svr_numbers(text))
    return frozenset(tokens - _FRAMING_TOKENS)


def _svr_tokens(tokens: Iterable[str]) -> frozenset[str]:
    return frozenset(token for token in tokens if re.fullmatch(r"svr\d+", token))


def timepoints(text: str) -> frozenset[int]:
    """Explicit timepoints in days, including SVR4/SVR12/SVR24 abbreviations.

    Bracketed time frames are real timepoints, so the brackets are unwrapped rather
    than dropped: ``[week 13]`` and ``[ Time Frame: Week 13 ]`` both parse to week 13.
    """
    cleaned = (text or "").replace("[", " ").replace("]", " ")
    cleaned = _NUMBER_WORD_TIME.sub(
        lambda match: str(_NUMBER_WORDS[match.group(1).lower()]), cleaned
    )
    # "Baseline"/"Day 1" is a reference point, not a contradicting timepoint.
    days = {day for day in canon.timepoint_days(cleaned) if day > 1}
    days.update(7 * number for number in _svr_numbers(text))
    return frozenset(days)


def _is_cutoff_timepoint(text: str) -> bool:
    """Whether a time frame marks an analysis boundary / event count, not a study visit."""
    return bool(_CUTOFF_TIME.search(text or ""))


def _timepoint_distance(left: frozenset[int], right: frozenset[int]) -> float:
    """Closest agreeing pair distance, for breaking ties between equal scores."""
    if not left or not right:
        return 0.0
    distances = [
        abs(a - b)
        for a in left
        for b in right
        if timepoints_agree(a, b)
    ]
    return min(distances) if distances else 0.0


def _period_labels(text: str) -> set[tuple[str, int]]:
    """Study period labels such as ('part', 2) or ('phase', 1)."""
    labels: set[tuple[str, int]] = set()
    for match in _PERIOD.finditer(text or ""):
        raw = match.group(2).lower()
        number = int(raw) if raw.isdigit() else _ROMAN.get(raw)
        if number:
            labels.add((match.group(1).lower(), number))
    return labels


# Light stemming for the only inflection that broke recall ("survival" vs
# "survive"): two tokens match when they share a 5+ character prefix and differ by
# at most two trailing characters. Short words are excluded so "pain" never matches
# "painting" and a single shared token can never carry a mapping.
def _same_letter(left: str, right: str) -> bool:
    # British/American spelling varies between "colonisation"/"colonization",
    # "organisation"/"organization"; s and z carry the same information here.
    return left == right or {left, right} == {"s", "z"}


def _prefix_match(left: str, right: str) -> bool:
    if left == right:
        return True
    if len(left) < 6 or len(right) < 6:
        return False
    limit = min(len(left), len(right))
    common = 0
    while common < limit and _same_letter(left[common], right[common]):
        common += 1
    return common >= 5 and len(left) - common <= 2 and len(right) - common <= 2


_SINGLE_TOKEN_CAP = 0.49


def _shared_tokens(a: frozenset[str], b: frozenset[str]) -> int:
    """Number of matched token pairs, counting exact and light-stem matches."""
    exact = a & b
    matched = len(exact)
    remaining_b = sorted(b - exact)
    for left in sorted(a - exact):
        for right in remaining_b:
            if _prefix_match(left, right):
                remaining_b.remove(right)
                matched += 1
                break
    return matched


def similarity(left: str, right: str) -> float:
    """Deterministic canonical-token score in [0, 1].

    Token F1 is the base score. Containment (shared / smaller side) lifts it when
    one side restates the other, but only when the shorter side is nearly fully
    covered. A single shared content token is capped below the mapping threshold so
    boilerplate never reaches it. Rows sharing an SVR timepoint token
    (SVR4/SVR12/SVR24) are the same outcome expressed with different wording and
    score at least 0.9.
    """
    a, b = _tokens(left), _tokens(right)
    shared = _shared_tokens(a, b)
    f1 = 2 * shared / (len(a) + len(b)) if shared else 0.0
    if len(a) >= 2 and len(b) >= 2:
        containment = shared / min(len(a), len(b))
        if containment >= _CONTAINMENT_FLOOR:
            f1 = max(f1, 0.95 * containment)
    if shared < 2 and shared == len(a) == len(b) == 1 and a == b:
        # An identical one-word outcome ("Function" vs "Function") is the same
        # outcome; only a *partial* single-token overlap is boilerplate noise.
        f1 = 1.0
    elif shared < 2:
        f1 = min(f1, _SINGLE_TOKEN_CAP)
    if _svr_numbers(left) & _svr_numbers(right):
        f1 = max(f1, 0.90)
    return f1


def map_sheet(
    sheet: CompareSheet, nct_id: str, registered: list[dict[str, str]]
) -> tuple[list[MappedRow], list[MappedRow]]:
    """Map each pre-specified row to the best same-role registered outcome.

    Returns (mapped, unmapped); unmapped rows carry the best score and a blank id.
    """
    mapped: list[MappedRow] = []
    unmapped: list[MappedRow] = []
    for row in sheet.rows:
        if row.role not in ("primary", "secondary") or row.status == "removed":
            continue
        row_timepoints = timepoints(row.text)
        row_is_cutoff = _is_cutoff_timepoint(row.text)
        row_periods = _period_labels(row.text)
        variants = _row_variants(row.text)
        candidates = [item for item in registered if item["role"] == row.role]

        # Score the measure title first; the description is only a fallback for a
        # candidate whose title does not reach the threshold, and is discounted so
        # an incidental description mention cannot steal a clean title match. Each
        # representation of the row (full text, head before the time frame) is tried.
        scored: list[tuple[dict[str, str], float, float]] = []
        for item in candidates:
            measure_score = max(
                similarity(variant, item["measure"]) for variant in variants
            )
            description_score = (
                0.85
                * max(similarity(variant, item["description"]) for variant in variants)
                if item.get("description")
                else 0.0
            )
            scored.append((item, measure_score, description_score))

        title_matches = [entry for entry in scored if entry[1] >= MAPPING_THRESHOLD]
        if title_matches:
            pool = title_matches
            use_description = False
        else:
            pool = scored
            use_description = True

        best: dict[str, str] | None = None
        best_key: tuple[float, float, float] | None = None
        best_score = 0.0
        for item, measure_score, description_score in pool:
            score = (
                max(measure_score, description_score)
                if use_description
                else measure_score
            )
            outcome_text = f"{item['time_frame']} {item['measure']}"
            outcome_timepoints = timepoints(outcome_text)
            outcome_periods = _period_labels(outcome_text)
            if (
                row_timepoints
                and outcome_timepoints
                and not row_is_cutoff
                and not _is_cutoff_timepoint(item["time_frame"])
                and not any(
                    timepoints_agree(a, b)
                    for a in row_timepoints
                    for b in outcome_timepoints
                )
            ):
                # A definite row timepoint and a definite outcome timepoint that
                # disagree beyond tolerance cannot answer each other: hard veto.
                continue
            if (
                row_periods
                and outcome_periods
                and not any(
                    kind == other_kind and number == other_number
                    for kind, number in row_periods
                    for other_kind, other_number in outcome_periods
                )
            ):
                # A row in Part 2 cannot answer the Part 1 version of an outcome.
                continue
            distance = _timepoint_distance(row_timepoints, outcome_timepoints)
            # Break ties by title score, then by the closest agreeing timepoint
            # (never by registered id / alphabetically).
            key = (score, measure_score, -distance)
            if best_key is None or key > best_key:
                best_key, best_score, best = key, score, item
        if best is not None and best_score >= MAPPING_THRESHOLD:
            mapped.append(
                MappedRow(
                    study=sheet.study,
                    nct_id=nct_id,
                    text=row.text,
                    role=row.role,
                    status=row.status,
                    registered_id=best["registered_id"],
                    registered_measure=best["measure"],
                    score=best_score,
                )
            )
        else:
            unmapped.append(
                MappedRow(
                    study=sheet.study,
                    nct_id=nct_id,
                    text=row.text,
                    role=row.role,
                    status=row.status,
                    registered_id="",
                    registered_measure=best["measure"] if best else "",
                    score=best_score,
                )
            )
    return mapped, unmapped


def aggregate_labels(
    mapped: list[MappedRow], registered: list[dict[str, str]]
) -> list[dict[str, str]]:
    """One gold row per registered outcome with a usable mapped COMPare row.

    Any reported timepoint wins. Insufficiently-pre-specified rows are ignored;
    an outcome whose every mapped row is unmarked or insufficient gets no gold row.
    """
    by_id: dict[str, list[MappedRow]] = {}
    for row in mapped:
        if row.registered_id:
            by_id.setdefault(row.registered_id, []).append(row)

    labels: list[dict[str, str]] = []
    for item in registered:
        rows = [
            row for row in by_id.get(item["registered_id"], ()) if row.status != "insufficient"
        ]
        statuses = [row.status for row in rows if row.status in ("reported", "missing")]
        if not statuses:
            continue
        if "reported" in statuses:
            category = "REPORTED"
        else:
            category = "MISSING_PRIMARY" if item["role"] == "primary" else "MISSING_SECONDARY"
        labels.append(
            {
                "registered_id": item["registered_id"],
                "role": item["role"],
                "measure": item["measure"],
                "time_frame": item["time_frame"],
                "category": category,
            }
        )
    return labels


# --- paper pinning -------------------------------------------------------


def doi_from_links(links: Iterable[str]) -> str:
    """Extract the assessed paper's DOI from a trial link, deterministically.

    NEJM/BMJ/Annals URLs usually carry the DOI. Lancet and ScienceDirect URLs carry
    an Elsevier PII, whose DOI is always ``10.1016/<PII>``.
    """
    for link in links:
        text = link or ""
        match = _DOI.search(text)
        if match:
            return match.group(0).rstrip(".,;)").lower()
        match = _PII.search(text)
        if match:
            return (
                f"10.1016/s{match.group(1)}-{match.group(2)}"
                f"({match.group(3)}){match.group(4)}-{match.group(5).lower()}"
            )
        match = _BMJ_ID.search(text)
        if match:
            return f"10.1136/bmj.{match.group(1).lower()}"
    return ""


def _title_key(title: str) -> str:
    text = unicodedata.normalize("NFKC", title or "").lower()
    text = re.sub(r"^the\s+", "", text)
    return _WHITESPACE.sub(" ", re.sub(r"[^a-z0-9]+", " ", text)).strip()


def _compact_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKC", title or "").lower())


def _same_title(left: str, right: str) -> bool:
    return _title_key(left) == _title_key(right) or _compact_key(left) == _compact_key(right)


def _year(text: str) -> str:
    match = re.search(r"\b(?:19|20)\d{2}\b", text or "")
    return match.group(0) if match else ""


def request_json(
    client: httpx.Client, url: str, params: dict[str, Any]
) -> dict[str, Any]:
    """GET JSON, retrying timeouts, 429 and 5xx three times with backoff.

    Any other error, or a transient error on the last attempt, propagates: a failed
    lookup must fail loudly instead of silently blanking pmid/pmcid/pub_date.
    """
    for attempt in range(RETRY_ATTEMPTS):
        try:
            response = client.get(
                url, params=params, headers={"User-Agent": TOOL_UA}, timeout=TIMEOUT
            )
        except httpx.TimeoutException:
            if attempt + 1 >= RETRY_ATTEMPTS:
                raise
            time.sleep(2**attempt)
            continue
        if response.status_code == 429 or response.status_code >= 500:
            if attempt + 1 >= RETRY_ATTEMPTS:
                response.raise_for_status()
            time.sleep(2**attempt)
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError(f"unreachable retry state for {url}")


def crossref_doi(
    client: httpx.Client, title: str, journal: str, year: str
) -> str:
    if not title:
        return ""
    params: dict[str, Any] = {
        "query.bibliographic": title,
        "rows": 10,
        "select": "DOI,title",
    }
    if year:
        params["filter"] = f"from-pub-date:{year}"
    for item in (request_json(client, CROSSREF_WORKS, params).get("message") or {}).get(
        "items"
    ) or []:
        titles = item.get("title") or []
        if titles and _same_title(str(titles[0]), title):
            return str(item.get("DOI") or "").lower()
    return ""


def europepmc_title_doi(client: httpx.Client, title: str) -> str:
    if not title or len(_compact_key(title)) < 12:
        return ""
    payload = request_json(
        client,
        EUROPEPMC_SEARCH,
        {
            "query": f'TITLE:"{title}"',
            "format": "json",
            "resultType": "core",
            "pageSize": 10,
        },
    )
    for result in (payload.get("resultList") or {}).get("result") or []:
        if _same_title(str(result.get("title") or ""), title):
            return str(result.get("doi") or "").lower()
    return ""


def resolve_doi(
    client: httpx.Client,
    links: Iterable[str],
    title: str,
    journal: str,
    year: str,
) -> tuple[str, str]:
    """Return (doi, source) for the paper COMPare assessed, or ("", "")."""
    doi = doi_from_links(links)
    if doi:
        return doi, "url"
    try:
        doi = crossref_doi(client, title, journal, year)
    except (httpx.HTTPError, ValueError):
        doi = ""
    if doi:
        return doi, "crossref"
    try:
        doi = europepmc_title_doi(client, title)
    except (httpx.HTTPError, ValueError):
        doi = ""
    if doi:
        return doi, "europepmc"
    return "", ""


def lookup_ids(client: httpx.Client, doi: str) -> dict[str, str]:
    """PMID/PMCID/journal/first-publication date for a DOI from Europe PMC."""
    if not doi:
        return {}
    payload = request_json(
        client,
        EUROPEPMC_SEARCH,
        {
            "query": f'DOI:"{doi}"',
            "format": "json",
            "resultType": "core",
            "pageSize": 3,
        },
    )
    for result in (payload.get("resultList") or {}).get("result") or []:
        if str(result.get("doi") or "").lower() != doi.lower():
            continue
        journal_info = result.get("journalInfo") or {}
        return {
            "pmid": str(result.get("pmid") or ""),
            "pmcid": str(result.get("pmcid") or ""),
            "journal": str(((journal_info.get("journal") or {}).get("title")) or ""),
            "pub_date": str(result.get("firstPublicationDate") or result.get("pubYear") or ""),
        }
    return {}


def load_id_cache(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(key).lower(): dict(value)
        for key, value in data.items()
        if isinstance(value, dict)
    }


def _save_id_cache(path: Path, cache: dict[str, dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(dict(sorted(cache.items())), indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def paper_open_access(client: httpx.Client, pmcid: str) -> bool:
    """Whether Europe PMC serves full text for this PMCID; retries transient 5xx."""
    if not pmcid:
        return False
    for attempt in range(3):
        try:
            return fetch_oa_paper(pmcid, client) is not None
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code if exc.response is not None else 0
            if status >= 500 and attempt < 2:
                time.sleep(2**attempt)
                continue
            return False
        except httpx.TimeoutException:
            # A slow full-text endpoint must not stall the whole import.
            return False
        except Exception:
            return False
    return False


def parse_publication_date(text: str) -> str:
    match = re.search(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", text or "")
    if match:
        try:
            return date(
                int(match.group(3)), int(match.group(2)), int(match.group(1))
            ).isoformat()
        except ValueError:
            return ""
    match = re.search(r"\b(\d{1,2})\s+([A-Za-z]{3,})\s+(\d{4})\b", text or "")
    if match and match.group(2).lower()[:3] in _MONTHS:
        try:
            return date(
                int(match.group(3)), _MONTHS[match.group(2).lower()[:3]], int(match.group(1))
            ).isoformat()
        except ValueError:
            return ""
    match = re.search(r"\b([A-Za-z]{3,})\s+(\d{1,2}),?\s+(\d{4})\b", text or "")
    if match and match.group(1).lower()[:3] in _MONTHS:
        try:
            return date(
                int(match.group(3)), _MONTHS[match.group(1).lower()[:3]], int(match.group(2))
            ).isoformat()
        except ValueError:
            return ""
    return ""


# --- import --------------------------------------------------------------


def _study_key(study: str) -> str:
    """Master sheet ids are unpadded ("3"); downloaded file stems are padded ("03")."""
    value = (study or "").strip()
    return str(int(value)) if value.isdigit() else value


def _read_sheets(compare_dir: Path) -> list[CompareSheet]:
    sheets_dir = compare_dir / "sheets"
    sheets: list[CompareSheet] = []
    for path in sorted(sheets_dir.glob("*.csv")):
        sheets.append(parse_sheet(path.read_text(encoding="utf-8-sig"), study=path.stem))
    return sheets


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    import csv

    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _write_rows(path: Path, header: Iterable[str], rows: list[dict[str, str]]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(header), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _write_mapping(path: Path, rows: list[MappedRow]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MAPPING_HEADER), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "study": row.study,
                    "nct_id": row.nct_id,
                    "role": row.role,
                    "compare_text": row.text,
                    "status": row.status,
                    "registered_id": row.registered_id,
                    "registered_measure": row.registered_measure,
                    "score": f"{row.score:.3f}",
                }
            )
    temp.replace(path)


def import_compare(
    compare_dir: Path,
    bench_dir: Path,
    client: httpx.Client,
    *,
    fetch_study_fn=fetch_study,
    resolve_doi_fn=resolve_doi,
    lookup_ids_fn=lookup_ids,
    open_access_fn=paper_open_access,
) -> ImportReport:
    compare_dir = Path(compare_dir)
    bench_dir = Path(bench_dir)
    master_entries = json.loads((compare_dir / "master.json").read_text(encoding="utf-8"))
    from bench.fetch_compare import parse_master

    master = {
        _study_key(entry["studyid"]): entry for entry in parse_master(master_entries)
    }

    grouped: dict[str, list[CompareSheet]] = {}
    report = ImportReport()
    for sheet in _read_sheets(compare_dir):
        registry_id = sheet.registry_id
        if not _NCT.fullmatch(registry_id):
            report.skipped.append((sheet.study, registry_id, "registry_not_nct"))
            continue
        grouped.setdefault(registry_id.upper(), []).append(sheet)

    cache_path = compare_dir / ID_CACHE_FILENAME
    id_cache = load_id_cache(cache_path)
    # Keep a resolved open_access value instead of re-probing Europe PMC: the
    # full-text check is slow and transiently flaky, and a rerun must be offline
    # and byte-identical. --refresh-open-access is the deliberate recompute.
    previous_rows = [
        row
        for row in _read_rows(bench_dir / "gold_trials.csv")
        if row.get("source") == "compare"
    ]
    previous_open_access = {
        row.get("nct_id", ""): row.get("open_access", "") for row in previous_rows
    }
    previous_doi = {
        row.get("nct_id", ""): row.get("doi", "") for row in previous_rows
    }

    def ids_for(target_doi: str) -> dict[str, str]:
        key = target_doi.lower()
        if key in id_cache:
            return id_cache[key]
        ids = lookup_ids_fn(client, target_doi)
        id_cache[key] = ids
        _save_id_cache(cache_path, id_cache)
        return ids

    trial_rows: list[dict[str, str]] = []
    outcome_rows: list[dict[str, str]] = []
    mapping_rows: list[MappedRow] = []
    trial_rows_by_nct: dict[str, dict[str, str]] = {}
    pending_oa: list[tuple[str, str]] = []

    for nct_id in sorted(grouped):
        sheets = grouped[nct_id]
        print(
            f"reading {nct_id} ({', '.join(sheet.study for sheet in sheets)})",
            file=sys.stderr,
            flush=True,
        )
        try:
            study = parse_ctgov_study(fetch_study_fn(client, nct_id))
        except Exception as exc:
            for sheet in sheets:
                report.skipped.append((sheet.study, nct_id, f"ctgov_failed:{exc}"))
            continue
        registered = study["outcomes"]
        if not registered:
            for sheet in sheets:
                report.skipped.append((sheet.study, nct_id, "no_registered_outcomes"))
            continue

        mapped: list[MappedRow] = []
        unmapped: list[MappedRow] = []
        for sheet in sheets:
            sheet_mapped, sheet_unmapped = map_sheet(sheet, nct_id, registered)
            mapped.extend(sheet_mapped)
            unmapped.extend(sheet_unmapped)
        mapping_rows.extend(mapped + unmapped)
        report.mapped += len(mapped)
        report.unmapped += len(unmapped)

        labels = aggregate_labels(mapped, registered)
        if not labels:
            for sheet in sheets:
                report.skipped.append((sheet.study, nct_id, "no_mapped_outcomes"))
            continue

        first = sheets[0]
        entry = master.get(_study_key(first.study), {})
        links = [
            entry.get("linktoonlinetrialreport", ""),
            *(sheet.trial_link for sheet in sheets),
        ]
        title = first.title or entry.get("trialtitle", "")
        journal = entry.get("journalname", "") or first.journal
        year = _year(entry.get("publicationdate", "") or first.publication_date)
        if previous_doi.get(nct_id):
            # Already pinned: do not re-derive the DOI from Crossref/Europe PMC on a
            # rerun, so the import stays offline and reproducible.
            doi, doi_source = previous_doi[nct_id], "cached"
        elif nct_id in PINNED_DOIS:
            # Pinned titles/links that no DOI lookup can resolve: skip the network.
            doi, doi_source = PINNED_DOIS[nct_id], "pinned"
        else:
            doi, doi_source = resolve_doi_fn(client, links, title, journal, year)
        ids = ids_for(doi) if doi else {}
        pmcid = ids.get("pmcid", "")
        print(
            f"[{nct_id}] {len(labels)} gold rows, doi={doi or '-'} "
            f"pmcid={pmcid or '-'}",
            file=sys.stderr,
            flush=True,
        )
        known_open_access = previous_open_access.get(nct_id, "")
        open_access = known_open_access if known_open_access in ("0", "1") else "0"
        if pmcid and known_open_access not in ("0", "1"):
            pending_oa.append((nct_id, pmcid))

        if doi:
            report.pinned.append(nct_id)
        else:
            report.unresolved_papers.append(nct_id)

        novel = sum(sheet.novel_added for sheet in sheets)
        discrepant = any(row["category"] == "MISSING_PRIMARY" for row in labels)
        notes = (
            f"compare studies={','.join(sheet.study for sheet in sheets)}"
            f"; doi_source={doi_source or 'none'}"
            "; novel role unrecorded by COMPare"
        )
        trial_row = {
            "nct_id": nct_id,
            "pmid": ids.get("pmid", ""),
            "pmcid": pmcid,
            "doi": doi,
            "audit_nct": "",
            "journal": journal,
            "pub_date": ids.get("pub_date", "")
            or parse_publication_date(entry.get("publicationdate", ""))
            or parse_publication_date(first.publication_date),
            "split": "",
            "open_access": open_access,
            "source": "compare",
            "gold_new_primary": "0",
            "gold_new_secondary": str(novel),
            "gold_discrepant": "1" if discrepant else "0",
            "notes": notes,
        }
        trial_rows.append(trial_row)
        trial_rows_by_nct[nct_id] = trial_row
        for label in labels:
            outcome_rows.append(
                {
                    "nct_id": nct_id,
                    "registered_id": label["registered_id"],
                    "role": label["role"],
                    "registered_measure": label["measure"],
                    "registered_time_frame": label["time_frame"],
                    "gold_category": label["category"],
                    "notes": "",
                }
            )
            report.labels[label["category"]] = report.labels.get(label["category"], 0) + 1

        report.trials.append(nct_id)

    # A single publication can report two registrations (COMPare 19A/19B share one
    # DOI). Resolving the DOI always lands on the first NCT, so pin those trials to
    # their own registry id; the paper they resolve to is the same publication.
    doi_counts: dict[str, int] = {}
    for row in trial_rows:
        if row["doi"]:
            doi_counts[row["doi"]] = doi_counts.get(row["doi"], 0) + 1
    for row in trial_rows:
        if row["doi"] and doi_counts[row["doi"]] > 1:
            row["audit_nct"] = row["nct_id"]
            row["notes"] += "; shared doi, audited by own nct"

    if pending_oa:
        # Full-text fetches are slow (Europe PMC can take ~60 s), so resolve them
        # concurrently; the gold rows themselves stay deterministic.
        unique_pmcids = sorted({pmcid for _, pmcid in pending_oa})
        with ThreadPoolExecutor(max_workers=min(4, len(unique_pmcids))) as pool:
            opened = dict(
                zip(
                    unique_pmcids,
                    pool.map(lambda pmcid: open_access_fn(client, pmcid), unique_pmcids),
                )
            )
        for nct_id, pmcid in pending_oa:
            if opened.get(pmcid):
                trial_rows_by_nct[nct_id]["open_access"] = "1"
        report.open_access = sorted(
            {nct_id for nct_id, pmcid in pending_oa if opened.get(pmcid)}
        )

    _merge_outputs(bench_dir, trial_rows, outcome_rows)
    report.open_access = sorted(
        row["nct_id"] for row in trial_rows if row.get("open_access") == "1"
    )
    _write_mapping(compare_dir / MAPPING_FILENAME, mapping_rows)
    report.low_scores = sorted(
        [row for row in mapping_rows if row.registered_id],
        key=lambda row: (row.score, row.nct_id, row.registered_id),
    )[:5]
    return report


def _merge_outputs(
    bench_dir: Path,
    trial_rows: list[dict[str, str]],
    outcome_rows: list[dict[str, str]],
) -> None:
    """Replace every ``source=compare`` row, keep hand-labelled ``oa_fallback`` rows."""
    old_trials = _read_rows(bench_dir / "gold_trials.csv")
    compare_ids = {
        row.get("nct_id", "") for row in old_trials if row.get("source") == "compare"
    }
    # A rerun must not invalidate an already-frozen split (split.sha256) or flip
    # open_access when Europe PMC is flaky. Both are recomputed explicitly:
    # split.py for the split, --refresh-open-access for the full-text check.
    old_splits = {
        row.get("nct_id", ""): row.get("split", "")
        for row in old_trials
        if row.get("source") == "compare"
    }
    old_open_access = {
        row.get("nct_id", ""): row.get("open_access", "")
        for row in old_trials
        if row.get("source") == "compare"
    }
    for row in trial_rows:
        nct_id = row.get("nct_id", "")
        if not row.get("split"):
            row["split"] = old_splits.get(nct_id, "")
        if old_open_access.get(nct_id) in ("0", "1"):
            row["open_access"] = old_open_access[nct_id]
    trials = [row for row in old_trials if row.get("source") != "compare"]
    outcomes = [
        row
        for row in _read_rows(bench_dir / "gold_outcomes.csv")
        if row.get("nct_id") not in compare_ids
    ]
    trials.extend(trial_rows)
    outcomes.extend(outcome_rows)
    _write_rows(bench_dir / "gold_trials.csv", TRIALS_HEADER, trials)
    _write_rows(bench_dir / "gold_outcomes.csv", OUTCOMES_HEADER, outcomes)


def _print_report(report: ImportReport) -> None:
    print(f"trials imported: {len(report.trials)}")
    print(f"papers pinned: {len(report.pinned)}")
    print(f"papers unresolved: {len(report.unresolved_papers)}")
    if report.unresolved_papers:
        print(f"  unresolved: {', '.join(report.unresolved_papers)}")
    print(f"open access: {len(report.open_access)}")
    if report.open_access:
        print(f"  open access: {', '.join(report.open_access)}")
    print(f"rows mapped: {report.mapped}, unmapped: {report.unmapped}")
    print(
        "labels: "
        + ", ".join(f"{name}={count}" for name, count in sorted(report.labels.items()))
    )
    if report.skipped:
        print(f"skipped sheets: {len(report.skipped)}", file=sys.stderr)
        for study, registry_id, reason in report.skipped:
            print(f"  {study} ({registry_id or '-'}): {reason}", file=sys.stderr)
    if report.low_scores:
        print("lowest-scoring mappings:", file=sys.stderr)
        for row in report.low_scores:
            print(
                f"  {row.score:.2f} {row.nct_id} {row.registered_id}: "
                f"{row.text[:70]!r} -> {row.registered_measure[:70]!r}",
                file=sys.stderr,
            )


def refresh_open_access(
    bench_dir: Path,
    client: httpx.Client,
    *,
    open_access_fn=paper_open_access,
) -> tuple[int, int]:
    """Recompute only ``open_access`` with the current paper parser.

    Every other column (including a frozen ``split``) is preserved. Returns
    (open-access trials, total trials).
    """
    bench_dir = Path(bench_dir)
    path = bench_dir / "gold_trials.csv"
    rows = _read_rows(path)
    pmcids = sorted({row.get("pmcid", "") for row in rows if row.get("pmcid")})
    if pmcids:
        with ThreadPoolExecutor(max_workers=min(4, len(pmcids))) as pool:
            opened = dict(
                zip(
                    pmcids,
                    pool.map(lambda pmcid: open_access_fn(client, pmcid), pmcids),
                )
            )
    else:
        opened = {}
    count = 0
    for row in rows:
        if row.get("pmcid"):
            row["open_access"] = "1" if opened.get(row["pmcid"]) else "0"
        count += row.get("open_access") == "1"
    _write_rows(path, TRIALS_HEADER, rows)
    return count, len(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare-dir", type=Path, default=Path(__file__).resolve().parent / "compare"
    )
    parser.add_argument("--bench-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--refresh-open-access",
        action="store_true",
        help="recompute only the open_access column (keeps split and every other column)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with httpx.Client() as client:
        if args.refresh_open_access:
            count, total = refresh_open_access(args.bench_dir, client)
            print(f"open access: {count} of {total} trials")
            return 0
        report = import_compare(args.compare_dir, args.bench_dir, client)
    _print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
