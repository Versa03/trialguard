"""Registered outcomes that are really baseline descriptors, and whether the paper reports them in a descriptive table.

Some registrations list participant characteristics (age, sex, height, weight) or baseline-only measurements as
outcomes. Extraction skips baseline rows by design, so such an outcome has no reported counterpart and would be flagged
MISSING. When the paper does present the same variable in its baseline-characteristics table, "missing" is wrong: the
honest status is that it was reported, but only as a baseline characteristic. Pure Python, no LLM, no network.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from trialguard import canon
from trialguard.models import Paper, RegisteredOutcome

# Never change over a trial, so the time frame says nothing about them.
FIXED_TERMS = frozenset(
    {"age", "sex", "gender", "race", "ethnicity", "height", "birth", "handedness", "education", "occupation",
     "comorbidity", "ancestry"}
)
# Can move during follow-up, so a registered later timepoint makes them real outcomes.
CHANGING_TERMS = frozenset({"weight", "bmi"})
DESCRIPTOR_TERMS = FIXED_TERMS | CHANGING_TERMS
# Same variable, other wording. Applied to both the registered measure and the table row label.
ALIASES = {
    "body weight": "weight",
    "body height": "height",
    "stature": "height",
    "body mass index": "bmi",
    "date of birth": "birth",
    "birth date": "birth",
    "gender": "sex",
}
# Words around a variable that do not change which variable it is.
FILLER = frozenset(
    {"baseline", "mean", "median", "sd", "iqr", "range", "n", "no", "number", "year", "yr", "kg", "g", "cm", "m",
     "kgm", "lb", "lbs", "pound", "kilogram", "centimeter", "centimetre", "meter", "metre", "percent", "min", "max",
     "participant", "patient", "subject", "athlete", "value", "data", "male", "female", "men", "women", "total",
     "characteristic", "unit", "collected", "measured", "in", "of", "at", "the"}
)
BASELINE_CUE = re.compile(
    r"\b(?:at |the |during |before |prior to |pre ?)?(?:baseline|day 0|day zero|enrol?lment|screening|"
    r"randomi[sz]ation|study entry|study start|pre ?(?:treatment|intervention|study)|visit 1|time 0)\b"
)
# "an average of 4 months" is how long the study ran, not a timepoint at which the variable was measured.
STUDY_SPAN = re.compile(
    r"\b(?:an? )?(?:average|mean|median) of [^,;.]*"
    r"|\b(?:through|until|throughout|during|over)(?: the)? (?:study|trial)(?: completion| duration| period| course)?\b"
)
LATER_TIMEPOINT = re.compile(
    r"\d|\b(?:week|month|year|day|hour|follow ?up|end of|discharge|post|after|final|completion|visit|cycle|"
    r"annual|monthly|weekly|daily)s?\b"
)
CAPTION_CUE = re.compile(
    r"\b(?:baseline|characteristics?|demographics?|descriptive|anthropometric|socio ?demographic|"
    r"participants?|patients?|subjects?|population|sample)\b"
)
SECTION_CUE = re.compile(
    r"\b(?:baseline (?:characteristics|data|demographics)|(?:demographic|participant|patient|subject) characteristics|"
    r"characteristics of (?:the )?(?:participants|patients|subjects|study (?:population|sample)))\b"
)
# A measure phrased as a change or an effect is an endpoint, whatever its time frame says.
EFFECT_WORDS = frozenset(
    {"change", "difference", "reduction", "decrease", "increase", "improvement", "loss", "gain", "response",
     "delta", "risk", "incidence", "event", "survival", "mortality", "death", "rate", "proportion", "score"}
)
PARENTHETICAL = re.compile(r"\([^)]*\)|\[[^\]]*\]")
ROW_SPLIT = re.compile(r"(?<!\\)\|")


def _plain(text: str) -> str:
    """Lowercase words only, parenthetical qualifiers dropped, aliases folded."""
    text = PARENTHETICAL.sub(" ", text.lower())
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = f" {text.strip()} "
    for phrase, term in ALIASES.items():
        text = text.replace(f" {phrase} ", f" {term} ")
    return text.strip()


def _core(text: str) -> frozenset[str]:
    return frozenset(canon._singular(w) for w in _plain(text).split()) - FILLER


def _later_timepoint(time_frame: str) -> bool:
    text = re.sub(r"[^a-z0-9]+", " ", time_frame.lower())
    text = STUDY_SPAN.sub(" ", BASELINE_CUE.sub(" ", text))
    return bool(LATER_TIMEPOINT.search(text))


def _baseline_only(time_frame: str) -> bool:
    text = re.sub(r"[^a-z0-9]+", " ", time_frame.lower())
    return bool(BASELINE_CUE.search(text)) and not _later_timepoint(time_frame)


def is_baseline_descriptor(outcome: RegisteredOutcome) -> bool:
    """A secondary outcome that names a participant characteristic or is measured only at baseline.

    Primary outcomes are never treated this way: a missing primary stays major. A characteristic that can change
    (weight, BMI) counts only when the time frame lists no follow-up timepoint, and any "change", "loss" or other
    word beyond the variable itself keeps the outcome a real endpoint.
    """
    if outcome.role != "secondary":
        return False
    core = _core(outcome.measure)
    if not core:
        return False
    if core & EFFECT_WORDS:
        return False
    if _baseline_only(outcome.time_frame):
        return True
    if not core <= DESCRIPTOR_TERMS:
        return False
    return core <= FIXED_TERMS or not _later_timepoint(outcome.time_frame)


def _rows(table: str) -> list[list[str]]:
    return [
        [cell.strip() for cell in ROW_SPLIT.split(line.strip().strip("|"))]
        for line in table.splitlines()
        if line.lstrip().startswith("|")
    ]


def _caption(table: str) -> str:
    lines = []
    for line in table.splitlines():
        if line.lstrip().startswith("|"):
            break
        lines.append(line)
    return " ".join(lines)


def _descriptive_tables(paper: Paper) -> Iterable[str]:
    for table in paper.tables:
        if CAPTION_CUE.search(_plain(_caption(table))):
            yield table


def _in_table(core: frozenset[str], table: str) -> bool:
    rows = _rows(table)
    labels = [row[0] for row in rows if row]
    if rows:
        labels.extend(rows[0])
    return any(_core(label) == core for label in labels if label)


def _in_section(core: frozenset[str], paper: Paper) -> bool:
    for section in paper.sections:
        if section.name == "table" or not SECTION_CUE.search(_plain(section.text[:160])):
            continue
        words = {canon._singular(w) for w in _plain(section.text).split()}
        if core <= words:
            return True
    return False


def reported_as_baseline(outcomes: Iterable[RegisteredOutcome], paper: Paper) -> frozenset[str]:
    """Ids of registered baseline descriptors that the paper presents in a descriptive table or baseline section.

    Needs full text: an abstract-only paper has neither, so nothing qualifies and no outcome is excused.
    """
    if paper.abstract_only:
        return frozenset()
    tables = list(_descriptive_tables(paper))
    found = set()
    for outcome in outcomes:
        if not is_baseline_descriptor(outcome):
            continue
        core = _core(outcome.measure)
        if any(_in_table(core, t) for t in tables) or _in_section(core, paper):
            found.add(outcome.id)
    return frozenset(found)
