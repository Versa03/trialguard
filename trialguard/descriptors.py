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
    {"age", "sex", "gender", "race", "ethnicity", "height", "birthdate", "handedness", "education", "occupation",
     "comorbidity", "ancestry"}
)
# Can move during follow-up, so a registered later timepoint makes them real outcomes.
CHANGING_TERMS = frozenset({"weight", "bmi"})
DESCRIPTOR_TERMS = FIXED_TERMS | CHANGING_TERMS
# Same variable, other wording. Applied to both the registered measure and the table row label.
# "birth" alone is not a descriptor: birth weight and birth length are outcomes.
ALIASES = {
    "body weight": "weight",
    "body height": "height",
    "stature": "height",
    "body mass index": "bmi",
    "date of birth": "birthdate",
    "birth date": "birthdate",
    "year of birth": "birthdate",
    "birth year": "birthdate",
    "gender": "sex",
    "mts": "m",
    "mt": "m",
}
# Words around a variable that do not change which variable it is.
FILLER = frozenset(
    {"baseline", "mean", "median", "sd", "iqr", "range", "n", "no", "number", "year", "yr", "yrs", "y", "hour", "hr",
     "hrs", "minute", "mins", "kg", "g", "cm", "m", "m2", "kgm", "lb", "lbs", "pound", "kilogram", "centimeter",
     "centimetre", "meter", "metre", "percent", "min", "max", "minmax", "participant", "patient", "subject", "athlete",
     "value", "data", "male", "female", "men", "women", "total", "characteristic", "unit", "collected", "measured",
     "in", "of", "at", "the"}
)
TIME_UNITS = frozenset({"hour", "hr", "hrs", "minute", "min", "mins", "year", "yr", "yrs", "y"})
TIME_NOUNS = frozenset({"time", "duration"})
MEASURE_UNITS = TIME_UNITS | frozenset(
    {"kg", "g", "mg", "ug", "cm", "m", "mm", "m2", "kgm", "lb", "lbs", "bpm", "mmhg", "dl", "ml", "l", "kcal", "iu",
     "second", "sec"}
)
PAREN_CONTENT = re.compile(r"\(([^)]+)\)")
GENERIC_CATEGORIES = frozenset(
    {"other", "none", "unknown", "total", "missing", "yes", "no", "normal", "abnormal", "low", "high", "mild",
     "moderate", "severe", "primary", "secondary", "tertiary", "stage", "grade", "class", "group", "category",
     "type", "level"}
)
# The whole time frame must be baseline-only: an allow-list, because CT.gov time frames are free text and every
# span or later timepoint ("through", "to", "and week 12", "study completion", "follow-up") means a real endpoint.
_BASELINE_ATOM = (
    r"(?:baseline|(?:day|week|month) 0|day zero|enrol?lment|screening|randomi[sz]ation|admission|study entry|"
    r"study start|pre ?(?:treatment|intervention|study)|visit 1|time 0)(?: (?:visit|assessment|measurement|value))?"
)
BASELINE_ONLY = re.compile(
    rf"(?:(?:at|on|the|during|before|prior to) )*{_BASELINE_ATOM}(?:(?: and | or | )(?:(?:at|on|the) )*{_BASELINE_ATOM})*"
)
# Study-duration boilerplate shared verbatim across all outcomes in a trial carries no per-outcome timing signal.
STUDY_BOILERPLATE = re.compile(
    r"(?:(?:from (?:baseline|randomi[sz]ation|enrol?lment|study start) )?"
    r"(?:through|until|up to|over|during) (?:the )?(?:study completion|end of study|study period|study duration|trial)|"
    r"study completion)"
    r"(?: (?:(?:an? )?(?:average|mean|median) of|approximately|approx|up to) \d+ (?:days?|weeks?|months?|years?))?"
)
# Words that make a measure an endpoint, whatever its time frame says. Checked on the full text, brackets included.
EFFECT_WORDS = frozenset(
    {"change", "difference", "reduction", "reduce", "reduced", "decrease", "decreased", "increase", "increased",
     "improvement", "improved", "loss", "lost", "gain", "gained", "response", "delta", "risk", "incidence", "event",
     "survival", "mortality", "death", "rate", "proportion", "score", "from", "versus", "vs", "after", "following",
     "within", "between", "trend", "slope", "velocity", "trajectory", "effect", "to", "over", "during", "week",
     "month", "day", "follow", "followup", "post", "final"}
)
# A table or section counts only when it says it is about the participants at baseline.
EXPLICIT_CAPTION = re.compile(
    r"\bbaseline\b|\bdemographics?\b|\bsocio ?demographics?\b|\banthropometric\b"
    r"|\bcharacteristics of (?:the )?(?:participants|patients|subjects|study (?:participants|patients|population|sample)|"
    r"sample)\b"
    r"|\b(?:participant|patient|subject|population|sample|study|clinical) characteristics\b"
)
# "Descriptive" alone is also used for results tables, so it needs row-label support (DESCRIPTIVE_MIN_ROWS).
DESCRIPTIVE_CAPTION = re.compile(r"\bdescriptive\b")
DESCRIPTIVE_MIN_ROWS = 2
# Caption or header wording of a results, safety or model table, even when it says "baseline" ("change from baseline").
NOT_BASELINE = re.compile(
    r"\b(?:changes?|differences?|regression|models?|adjusted|odds|hazard|ratios?|correlations?|associations?|adverse|"
    r"safety|events?|outcomes?|effects?|results?|improvements?|responses?|follow ?up|post|after|weeks?|months?|"
    r"endpoints?|end of)\b"
    r"|\b(?:day|year)s? \d+|\b\d+ (?:day|year)s?\b"
)
SECTION_TITLE = re.compile(
    r"\b(?:baseline (?:characteristics|data|demographics)|(?:demographic|participant|patient|subject) characteristics|"
    r"characteristics of (?:the )?(?:participants|patients|subjects|study (?:population|sample)))\b"
)
# A single paragraph inside Results/Methods that explicitly presents baseline/demographic sample data (never comparison/attrition/events).
DEMOGRAPHIC_PARA = re.compile(
    r"\b(?:baseline|demographic|socio ?demographic)(?: and [a-z]+)* (?:characteristics?|characteristic data|demographics?)\b"
    r"|\b(?:participant|patient|subject)s?(?: and [a-z]+)* characteristics?\b"
    r"|\bdemographics?\b"
)
NOT_BASELINE_PARA = re.compile(
    r"\b(?:similar|comparable|differ(?:ence|ed|ing)?|dropouts?|withdr[ae]w\w*|lost|loss|follow ?up|adverse|"
    r"efficacy|safety|outcomes?|endpoints?|responded|responders?|responses?|remissions?|hospitali[sz]ed|"
    r"hospitali[sz]ation|relapsed?|achieved?|achieve|occurred|developed|experienced|treatment|placebo|"
    r"significant(?:ly)?|mortality|survival|died|deaths?|improved?|improvements?|events?|favo[u]?rabl[ey]|"
    r"complications?|recurrence|progression|toxicity)\b"
)
_SEX_COMPOSITION = re.compile(
    r"\b(?:were|was|are|is)\s+(?:the\s+other\s+)?(?:\d+(?:\.\d+)?%?\s+)?(?:male|female|men|women)\b"
    r"|\b\d+(?:\.\d+)?%?\s+(?:of\s+(?:the\s+)?(?:participants?|patients?|subjects?|athletes?|sample|cohort)\s+)?(?:were|was|are|is)\s+(?:male|female|men|women)\b"
    r"|\b(?:male|female|men|women)\b.*\b(?:were\s+)?(?:included|enrol?led|recruited|randomi[sz]ed|participated|studied|analy[sz]ed|evaluated)\b"
    r"|\b(?:included|enrol?led|recruited|randomi[sz]ed|participated|comprised|consisted\s+of)\b.*\b(?:male|female|men|women)\b"
)
_AGE_COMPOSITION = re.compile(
    r"\b(?:mean|median|average)\b[^.;]*\bage\b[^.;]*\b(?:was|were|is)\s+\d"
    r"|\bage\b\s+(?:was|were|is)\s+\d"
)
ROW_SPLIT = re.compile(r"(?<!\\)\|")
SENTENCE_SPLIT = re.compile(r"(?<=[.;])\s+")


def _plain(text: str) -> str:
    """Lowercase words only, aliases folded. Bracketed words are kept: "Weight (at week 12)" is not "Weight"."""
    text = re.sub(r"\bmin\s*[-/]\s*max\b", "minmax", text.lower())
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = f" {text.strip()} "
    for phrase, term in ALIASES.items():
        text = text.replace(f" {phrase} ", f" {term} ")
    return text.strip()


def _time_units(words: frozenset[str]) -> frozenset[str]:
    units = words & TIME_UNITS
    return units - {"min"} if "max" in words else units


def _words(text: str) -> frozenset[str]:
    return frozenset(canon._singular(w) for w in _plain(text).split())


def _core(text: str) -> frozenset[str]:
    return _words(text) - FILLER


def _label_core(text: str) -> frozenset[str]:
    core = _core(text)
    if core:
        return core
    words = _words(text)
    if words & {"male", "men"} and words & {"female", "women"}:
        return frozenset({"sex"})
    return core


def _normal(time_frame: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", time_frame.lower()).strip()


def _baseline_only(time_frame: str) -> bool:
    return bool(BASELINE_ONLY.fullmatch(_normal(time_frame)))


def _uninformative_time_frames(outcomes: list[RegisteredOutcome]) -> bool:
    """True when a trial gives all >=2 registered outcomes the same empty or study-duration boilerplate."""
    if len(outcomes) < 2:
        return False
    norms = {_normal(o.time_frame) for o in outcomes}
    if len(norms) != 1:
        return False
    tf = next(iter(norms))
    return not tf or bool(STUDY_BOILERPLATE.fullmatch(tf))


def is_baseline_descriptor(outcome: RegisteredOutcome) -> bool:
    """A secondary outcome that names a participant characteristic or is measured only at baseline.

    Primary outcomes are never treated this way: a missing primary stays major. Any change/effect word anywhere in the
    measure, brackets included, keeps it a real endpoint. A time frame excuses a measure only when it is baseline-only
    from start to end. Characteristics that cannot change (age, sex, height) need no time frame; weight and BMI can,
    so they need a baseline-only time frame.
    """
    if outcome.role != "secondary":
        return False
    if _words(outcome.measure) & EFFECT_WORDS:
        return False
    core = _core(outcome.measure)
    if not core:
        return False
    if _baseline_only(outcome.time_frame):
        return True
    if not core <= DESCRIPTOR_TERMS:
        return False
    return core <= FIXED_TERMS


def _parsed_rows(table: str) -> list[tuple[int, bool, list[str]]]:
    """Return (first_cell_indent, has_bullet, stripped_cells) for each pipe row."""
    parsed: list[tuple[int, bool, list[str]]] = []
    for line in table.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        raw_cells = ROW_SPLIT.split(line.strip().strip("|"))
        raw_c0 = raw_cells[0] if raw_cells else ""
        indent = len(raw_c0) - len(raw_c0.lstrip())
        bullet = bool(re.match(r"^\s*[-*•–—]\s+", raw_c0))
        cells = [c.strip() for c in raw_cells]
        if bullet and cells:
            cells[0] = re.sub(r"^[-*•–—]\s+", "", cells[0]).strip()
        parsed.append((indent, bullet, cells))
    return parsed


def _rows(table: str) -> list[list[str]]:
    return [cells for _, _, cells in _parsed_rows(table)]


def _caption(table: str) -> str:
    lines = []
    for line in table.splitlines():
        if line.lstrip().startswith("|"):
            break
        lines.append(line)
    return " ".join(lines)


def _row_labels(rows: list[list[str]]) -> list[frozenset[str]]:
    return [_label_core(row[0]) for row in rows if row and row[0]]


def _is_descriptive_table(table: str) -> bool:
    caption = _plain(_caption(table))
    rows = _rows(table)
    if not rows or NOT_BASELINE.search(caption) or NOT_BASELINE.search(_plain(" ".join(rows[0]))):
        return False
    if EXPLICIT_CAPTION.search(caption):
        return True
    if not DESCRIPTIVE_CAPTION.search(caption):
        return False
    terms = {c for c in _row_labels(rows[1:]) if len(c) == 1 and c <= DESCRIPTOR_TERMS}
    return len(terms) >= DESCRIPTIVE_MIN_ROWS


def _matches_row(reg_measure: str, row_label: str) -> bool:
    reg_core = _core(reg_measure)
    row_core = _label_core(row_label)
    if not reg_core or not row_core:
        return False
    if reg_core == row_core:
        return True
    reg_words = _words(reg_measure)
    row_words = _words(row_label)
    if _time_units(row_words) and (reg_core - TIME_NOUNS) == row_core:
        return True
    if _time_units(reg_words) and (row_core - TIME_NOUNS) == reg_core:
        return True
    return False


def _has_unit_or_descriptor(label: str) -> bool:
    for group in PAREN_CONTENT.findall(label):
        g_words = _words(group)
        if _time_units(g_words) or (g_words & (MEASURE_UNITS - {"min"})):
            return True
    core = _label_core(label)
    return bool(core and core <= DESCRIPTOR_TERMS)


def _is_block_continuation(
    cells: list[str], indent: int, bullet: bool, header_indent: int, meta: dict[str, bool | None]
) -> bool:
    vals = " ".join(cells[1:])
    if "±" in vals or "+/-" in vals or _has_unit_or_descriptor(cells[0]):
        return False
    has_pct = "%" in vals
    if meta["sub_indented"] is None:
        meta["sub_indented"] = bullet or (indent >= header_indent + 2)
        meta["has_pct"] = has_pct
        meta["has_num_only"] = bool(re.fullmatch(r"[\d,\s/]+", vals))
        return True
    if meta["sub_indented"] and not (bullet or indent >= header_indent + 2):
        return False
    if meta["has_pct"] and not has_pct and re.search(r"\d", vals):
        return False
    if not meta["has_pct"] and has_pct:
        return False
    if meta["has_num_only"] and re.search(r"[.()]", vals):
        return False
    return True


def _categorical_blocks(table: str) -> list[tuple[str, list[str]]]:
    """(header, sub-row labels) grouped under empty-value header rows until non-category rows resume."""
    blocks: list[tuple[str, list[str]]] = []
    header: str | None = None
    header_indent = 0
    current: list[str] = []
    meta: dict[str, bool | None] = {"sub_indented": None, "has_pct": None, "has_num_only": None}
    for indent, bullet, cells in _parsed_rows(table)[1:]:
        if not cells or not cells[0]:
            if header and len(current) >= 2:
                blocks.append((header, current))
            header, current = None, []
            continue
        if all(not cell for cell in cells[1:]):
            if header and len(current) >= 2:
                blocks.append((header, current))
            if _words(cells[0]) & EFFECT_WORDS:
                header, current = None, []
            else:
                header, header_indent, current = cells[0], indent, []
                meta = {"sub_indented": None, "has_pct": None, "has_num_only": None}
        elif header is not None:
            if _is_block_continuation(cells, indent, bullet, header_indent, meta):
                current.append(cells[0])
            else:
                if len(current) >= 2:
                    blocks.append((header, current))
                header, current = None, []
    if header and len(current) >= 2:
        blocks.append((header, current))
    return blocks


def _matches_categorical_block(outcome: RegisteredOutcome, table: str) -> bool:
    if not outcome.description.strip():
        return False
    measure_core = _core(outcome.measure)
    if not measure_core:
        return False
    desc_words = _words(outcome.description)
    for header, block in _categorical_blocks(table):
        header_core = _core(header)
        if not ((header_core & measure_core) - GENERIC_CATEGORIES):
            continue
        if any(_words(label) & EFFECT_WORDS for label in block):
            continue
        matched = sum(
            1
            for label in block
            if (c := _core(label)) and not (c <= GENERIC_CATEGORIES) and c <= desc_words
        )
        if matched >= 2 and matched * 2 >= len(block):
            return True
    return False


def _in_table(outcome: RegisteredOutcome, table: str) -> bool:
    rows = _rows(table)
    if any(row and row[0] and _matches_row(outcome.measure, row[0]) for row in rows[1:]):
        return True
    return _matches_categorical_block(outcome, table)


def _sentence_matches(core: frozenset[str], sentence: str) -> bool:
    words = _words(sentence)
    if not re.search(r"\d", sentence) or words & EFFECT_WORDS:
        return False
    if core <= words:
        return True
    return core == frozenset({"sex"}) and bool(words & {"male", "man", "men"}) and bool(words & {"female", "woman", "women"})


def _demographic_sentence_matches(core: frozenset[str], sentence: str) -> bool:
    if not _sentence_matches(core, sentence):
        return False
    plain = _plain(sentence)
    if NOT_BASELINE_PARA.search(plain):
        return False
    if core == frozenset({"sex"}):
        return bool(_SEX_COMPOSITION.search(plain))
    if core == frozenset({"age"}):
        return bool(_AGE_COMPOSITION.search(plain))
    return False


def _in_section(core: frozenset[str], paper: Paper) -> bool:
    """A baseline-titled section (or demographic composition paragraph for sex/age) with no outcome wording."""
    for section in paper.sections:
        if section.name == "table":
            continue
        title, _, body = section.text.partition("\n\n")
        if len(title) <= 80 and SECTION_TITLE.search(_plain(title)):
            if any(_sentence_matches(core, s) for s in SENTENCE_SPLIT.split(body)):
                return True
        if core <= {"sex", "age"}:
            for para in section.text.split("\n\n"):
                plain_para = _plain(para)
                if DEMOGRAPHIC_PARA.search(plain_para) and not NOT_BASELINE_PARA.search(plain_para):
                    if any(_demographic_sentence_matches(core, s) for s in SENTENCE_SPLIT.split(para)):
                        return True
    return False


def reported_as_baseline(outcomes: Iterable[RegisteredOutcome], paper: Paper) -> frozenset[str]:
    """Ids of registered baseline descriptors that the paper presents in a descriptive table or baseline section.

    Needs full text: an abstract-only paper has neither, so nothing qualifies and no outcome is excused.
    """
    if paper.abstract_only:
        return frozenset()
    outcomes_list = list(outcomes)
    uninformative_tfs = _uninformative_time_frames(outcomes_list)
    tables = [t for t in paper.tables if _is_descriptive_table(t)]
    found = set()
    for outcome in outcomes_list:
        if outcome.role != "secondary" or (_words(outcome.measure) & EFFECT_WORDS):
            continue
        core = _core(outcome.measure)
        if not core:
            continue
        known = is_baseline_descriptor(outcome)
        if not (known or uninformative_tfs):
            continue
        if any(_in_table(outcome, t) for t in tables) or (known and _in_section(core, paper)):
            found.add(outcome.id)
    return frozenset(found)
