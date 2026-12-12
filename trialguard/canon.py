"""FR-5: canonical text, timepoints, metric classes, composites and conflict vetoes.

Everything here is pure Python. Text is canonicalised once per outcome; the
matcher only ever sees `text`, `tokens`, `metric_class`, `timepoint_days` and
the composite fields.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from functools import lru_cache
from importlib import resources
from typing import Any

from trialguard.models import (
    AlignedOutcome,
    CanonicalOutcome,
    MetricClass,
    RegisteredOutcome,
)

_DATA_PACKAGE = "trialguard.data"

_UNIT_FACTORS = {"hours": 1 / 24, "days": 1.0, "weeks": 7.0, "months": 30.44, "years": 365.0}
_UNIT_SINGULAR = {
    "hour": "hours",
    "day": "days",
    "week": "weeks",
    "month": "months",
    "year": "years",
}
_UNIT_ALIASES = {
    "wk": "weeks",
    "wks": "weeks",
    "mo": "months",
    "mos": "months",
    "yr": "years",
    "yrs": "years",
    "hr": "hours",
    "hrs": "hours",
}
_UNIT_ABBREVIATION = re.compile(r"(?<![a-z0-9])(wk|wks|mo|mos|yr|yrs|hr|hrs)(?![a-z0-9])")
# "30d", "6m", "2yr", "24h": a number glued to its unit. No whitespace is
# allowed for the single-letter forms, so "Phase 2 H" never becomes hours.
_ATTACHED_UNIT = re.compile(r"(\d+(?:\.\d+)?)(wks?|mos?|yrs?|hrs?|h|d|m)(?![a-z0-9])")
_ATTACHED_UNITS = {
    "wk": "weeks",
    "wks": "weeks",
    "mo": "months",
    "mos": "months",
    "yr": "years",
    "yrs": "years",
    "hr": "hours",
    "hrs": "hours",
    "h": "hours",
    "d": "days",
    "m": "months",
}
# "12-month", "24-week": a hyphen between a number and its unit is a space.
_HYPHEN_UNIT = re.compile(
    r"(\d+(?:\.\d+)?)\s*[-\u2013\u2014]\s*"
    r"(?=(?:hours?|days?|weeks?|months?|years?|wks?|mos?|yrs?|hrs?)\b)"
)
# "Weeks: 4, 12 and 24": a colon introduced by the unit is list glue.
_UNIT_COLON = re.compile(r"\b(hours?|days?|weeks?|months?|years?)\s*:\s*")
_TOKEN = re.compile(r"\d+(?:\.\d+)?|[a-z]+|[^\sa-z0-9]")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_WORD = re.compile(r"[a-z]+")
_LIST_SEPARATORS = frozenset({",", "and", "or", "to", "through", "thru", "-", "–", "—", "/", "&"})
_TIME_CUES = frozenset(
    {
        "at",
        "after",
        "by",
        "until",
        "during",
        "from",
        "between",
        "within",
        "over",
        "throughout",
        "for",
        "in",
        "of",
        "on",
        "to",
        "up",
        "endpoint",
        "end",
    }
)
_BASELINE = re.compile(r"(?<![a-z0-9])baselines?(?![a-z0-9])")
_REPEATED_WORD = re.compile(r"(?<![a-z0-9])([a-z0-9]+)(?:\s+\1)+(?![a-z0-9])")
_COMPOSITE_TAIL = re.compile(r"\bcomposite\b([^.;]*)")
_LEADING_COMPOSITE_WORDS = frozenset(
    {
        "endpoint",
        "outcome",
        "measure",
        "efficacy",
        "safety",
        "of",
        "including",
        "consisting",
        "defined",
        "as",
        "the",
        "a",
        "an",
        "was",
        "were",
        "is",
        "primary",
        "secondary",
        "co",
    }
)


@lru_cache(maxsize=None)
def _load(name: str) -> Any:
    return json.loads(resources.files(_DATA_PACKAGE).joinpath(name).read_text(encoding="utf-8"))


def _phrase_pattern(phrase: str, *, plural: bool = False) -> re.Pattern[str]:
    words = phrase.split()
    body = [re.escape(word) for word in words]
    if plural and len(words[-1]) > 3:
        body[-1] += "s?"
    return re.compile(r"(?<![a-z0-9])" + r"\s+".join(body) + r"(?![a-z0-9])")


@lru_cache(maxsize=None)
def _ordered(mapping_items: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
    # Longest phrase first so "ldl c" is expanded before the bare "ldl".
    return tuple(sorted((key for key, _ in mapping_items), key=lambda key: (-len(key), key)))


def _apply_phrases(text: str, mapping: dict[str, str], *, plural: bool = False) -> str:
    for phrase in _ordered(tuple(mapping.items())):
        text = _phrase_pattern(phrase, plural=plural).sub(mapping[phrase], text)
    return text


@lru_cache(maxsize=None)
def _ambiguous_acronyms() -> tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...]:
    entries: list[tuple[str, str, tuple[tuple[str, str], ...]]] = []
    for acronym, spec in _load("synonyms.json")["ambiguous_acronyms"].items():
        contexts = tuple(
            (context.lower(), expansion.lower())
            for context, expansion in sorted(
                spec.get("contexts", {}).items(), key=lambda item: -len(item[0])
            )
        )
        entries.append((re.escape(acronym), spec["expand"].lower(), contexts))
    return tuple(entries)


def _expand_ambiguous_acronyms(text: str) -> str:
    """Expand short acronyms only in their uppercase form, with context guards.

    Lowercasing first would turn "per os" or "cost cap" into clinical concepts.
    """
    for acronym, expansion, contexts in _ambiguous_acronyms():
        pattern = re.compile(r"(?<![A-Za-z0-9])" + acronym + r"(?![A-Za-z0-9])")

        def replace(
            match: re.Match[str],
            expansion: str = expansion,
            contexts: tuple[tuple[str, str], ...] = contexts,
        ) -> str:
            before = re.sub(r"[^a-z0-9]+$", "", text[: match.start()].lower())
            for context, context_expansion in contexts:
                # Multi-word/domain contexts ("sf-36", "assisted reproductive")
                # sit before intervening words: "SF-36 bodily pain (BP)".
                if (" " in context or "-" in context) and context in before:
                    return context_expansion
                if before.endswith(context):
                    return context_expansion
            return expansion

        text = pattern.sub(replace, text)
    return text


# "Long Form Words (ACR)": an inline acronym definition written inside one
# outcome's own text. The parenthetical must be a bare 2-10 char token, so
# "(n=120)", "(95% CI)" and "(primary)" never qualify.
_ACRONYM_PAREN = re.compile(r"\(\s*([A-Za-z0-9]{2,10})\s*\)")
_ACRONYM_WORD = re.compile(r"[A-Za-z0-9]+")
# Function words may sit inside a long form without contributing an initial:
# "quality of life (QOL)", "state of the art (SOTA)".
_ACRONYM_SMALL_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "in",
        "is",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


def _valid_inline_acronym(acronym: str) -> bool:
    """Mostly-uppercase letters/digits, at least one uppercase letter."""
    if not any(c.isupper() for c in acronym):
        return False
    strong = sum(1 for c in acronym if c.isupper() or c.isdigit())
    weak = sum(1 for c in acronym if c.islower())
    return strong > weak


def _inline_long_form(before: str, acronym: str) -> str | None:
    """Shortest word run ending at the parenthesis whose initials spell `acronym`.

    Words are matched right-to-left; only small function words may be skipped
    inside the run, so the long form must end immediately before "(". Returns
    the span's words joined, or None when no valid long form exists.
    """
    words = [(m.group(), m.start(), m.end()) for m in _ACRONYM_WORD.finditer(before)]
    if len(words) < len(acronym) or not words:
        return None
    target = [c.upper() for c in acronym]
    if words[-1][0][0].upper() != target[-1]:
        return None
    chosen = [len(words) - 1]
    pos = len(words) - 1
    for letter in reversed(target[:-1]):
        k = pos - 1
        while k >= 0:
            word = words[k][0]
            if word[0].upper() == letter:
                chosen.append(k)
                pos = k
                break
            if word.lower() not in _ACRONYM_SMALL_WORDS:
                return None
            k -= 1
        else:
            return None
    # A long form cannot start or end on a function word: "end of the study
    # (OS)" must not define OS as "of the study".
    if (
        words[chosen[-1]][0].lower() in _ACRONYM_SMALL_WORDS
        or words[-1][0].lower() in _ACRONYM_SMALL_WORDS
    ):
        return None
    # The span and the gap before "(" must be clause-clean: no sentence or
    # clause punctuation may sit inside the long form or between its last
    # word and the parenthesis ("diabetes, insulin (DI)").
    if re.search(r"[.!?;,:()\[\]]", before[words[chosen[-1]][1] :]):
        return None
    return " ".join(w for w, _, _ in words[chosen[-1] :])


def _curated_acronym(acronym: str) -> bool:
    """synonyms.json already maps this acronym; its curated expansion wins ("LDL" -> "ldl cholesterol")."""
    data = _load("synonyms.json")
    return acronym.lower() in data["acronyms"] or acronym in data["ambiguous_acronyms"]


def _inline_acronym_definitions(*texts: str) -> dict[str, str]:
    """Acronym -> long form, defined only inside the given texts of one outcome."""
    definitions: dict[str, str] = {}
    for text in texts:
        for match in _ACRONYM_PAREN.finditer(text):
            acronym = match.group(1)
            if acronym in definitions or not _valid_inline_acronym(acronym) or _curated_acronym(acronym):
                continue
            long_form = _inline_long_form(text[: match.start()], acronym)
            # "HIV Infection Value (HIV)" contains its own acronym; expanding it
            # would repeat the rest of the long form.
            if long_form and not re.search(rf"(?<![A-Za-z0-9]){re.escape(acronym)}(?![A-Za-z0-9])", long_form):
                definitions[acronym] = long_form
    return definitions


def registry_acronym_definitions(outcomes: Sequence[RegisteredOutcome]) -> dict[str, str]:
    """Acronym -> long form defined across a trial's registered measures and descriptions."""
    # An acronym defined two different ways anywhere in the registry is
    # ambiguous; guessing one would match a bare paper acronym to the wrong
    # outcome, so it is left unexpanded.
    forms: dict[str, dict[str, str]] = {}
    for text in (*(o.measure for o in outcomes), *(o.description for o in outcomes)):
        for acronym, long_form in _inline_acronym_definitions(text.strip()).items():
            forms.setdefault(acronym, {}).setdefault(_canonical_text(long_form), long_form)
    return {
        acronym: next(iter(by_canonical.values()))
        for acronym, by_canonical in forms.items()
        if len(by_canonical) == 1
    }


def _merge_acronym_definitions(
    own: Mapping[str, str], shared: Mapping[str, str] | None
) -> dict[str, str]:
    if not shared:
        return dict(own)
    # Curated synonyms.json acronyms always win, and an outcome's own inline
    # definition overrides any trial-wide definition from another outcome.
    merged = {
        acronym: long_form
        for acronym, long_form in shared.items()
        if _valid_inline_acronym(acronym) and not _curated_acronym(acronym)
    }
    merged.update(own)
    return merged


def _expand_inline_acronyms(text: str, definitions: dict[str, str]) -> str:
    """Whole-word, case-sensitive replacement of each defined acronym.

    A "(ACR)" occurrence is dropped only at an actual definition site — where
    a matching long form sits immediately before it — because the long form
    already precedes it and expanding would double it ("Units (AAU)" must not
    become "Units Arbitrary ... Units"). Any other "(ACR)" is a use of an
    acronym defined elsewhere in the outcome's own text, so it expands to the
    long form: "Survival (PFS)" becomes "Survival (progression free
    survival)", keeping qualifier vetoes like overall-vs-progression-free
    survival intact.
    """
    for acronym in sorted(definitions, key=len, reverse=True):
        long_form = definitions[acronym]
        paren = re.compile(r"\(\s*" + re.escape(acronym) + r"\s*\)")

        def replace(match: re.Match[str]) -> str:
            if _inline_long_form(text[: match.start()], acronym) is not None:
                return " "
            return f" ({long_form}) "

        text = paren.sub(replace, text)
        text = re.sub(
            r"(?<![A-Za-z0-9-])" + re.escape(acronym) + r"(?![A-Za-z0-9-])",
            lambda _match, lf=long_form: lf,
            text,
        )
    return text


def _collapse_repeats(text: str) -> str:
    while True:
        collapsed = _REPEATED_WORD.sub(r"\1", text)
        if collapsed == text:
            return text
        text = collapsed


def _canonical_text(text: str) -> str:
    data = _load("synonyms.json")
    normalised = unicodedata.normalize("NFKC", text or "")
    normalised = _expand_ambiguous_acronyms(normalised)
    normalised = normalised.lower().replace("%", " percent ")
    normalised = re.sub(r"[^a-z0-9]+", " ", normalised)
    normalised = _apply_phrases(normalised, data["acronyms"], plural=True)
    normalised = _apply_phrases(normalised, data["spellings"], plural=True)
    normalised = _apply_phrases(normalised, data["synonyms"], plural=True)
    normalised = _collapse_repeats(normalised)
    return re.sub(r"\s+", " ", normalised).strip()


@lru_cache(maxsize=None)
def _stopwords() -> frozenset[str]:
    return frozenset(_load("synonyms.json")["stopwords"])


@lru_cache(maxsize=None)
def _singular_exceptions() -> frozenset[str]:
    return frozenset(_load("synonyms.json")["singular_exceptions"])


# Greek plurals in -ses whose singular is -sis, e.g. diagnoses -> diagnosis.
# "doses"/"cases"/"causes" are ordinary -se nouns and must not take this path.
_GREEK_SIS_SINGULARS = frozenset(
    {
        "analysis",
        "apoptosis",
        "cirrhosis",
        "diagnosis",
        "fibrosis",
        "metastasis",
        "necrosis",
        "nephrosis",
        "prognosis",
        "psychosis",
        "sclerosis",
        "sepsis",
        "stenosis",
        "thrombosis",
    }
)


def _singular(word: str) -> str:
    if word in _singular_exceptions():
        return word
    if len(word) > 4 and word.endswith("ses"):
        candidate = word[:-3] + "sis"
        if candidate in _GREEK_SIS_SINGULARS:
            return candidate
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    # Only -sses takes -es (processes -> process, masses -> mass). Ordinary
    # -ses nouns (diseases, doses, responses, relapses) just drop the s.
    if len(word) > 4 and word.endswith(("sses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _tokens(text: str) -> frozenset[str]:
    stop = _stopwords()
    return frozenset(
        token
        for token in (_singular(word) for word in text.split())
        if token and token not in stop
    )


def _token_f1(lhs: frozenset[str], rhs: frozenset[str]) -> float:
    if not lhs or not rhs:
        return 0.0
    shared = len(lhs & rhs)
    if not shared:
        return 0.0
    precision = shared / len(lhs)
    recall = shared / len(rhs)
    return 2 * precision * recall / (precision + recall)


def _known_components(text: str) -> set[str]:
    components: set[str] = set()
    for phrase, parts in _load("composites.json").items():
        if _phrase_pattern(phrase).search(text):
            components.update(_canonical_text(part) for part in parts)
    return components


def _composite_sentences(description: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", description)
    return [sentence for sentence in sentences if sentence.strip().lower().startswith("composite of")]


def _parse_composite_phrase(raw: str) -> frozenset[str]:
    # Expand uppercase short acronyms before lowercasing so "MI" stays a
    # myocardial infarction inside the component list.
    expanded = _expand_ambiguous_acronyms(unicodedata.normalize("NFKC", raw or ""))
    low = expanded.lower()
    match = _COMPOSITE_TAIL.search(low)
    if not match:
        return frozenset()
    tail = re.sub(r"[^a-z0-9%\s,;/+&]", " ", match.group(1))
    words = tail.split()
    while words and words[0] in _LEADING_COMPOSITE_WORDS:
        words.pop(0)
    joined = re.sub(r"\b(?:and|or|plus)\b", ",", " ".join(words))
    parts = re.split(r"\s*[,;/+&]\s*", joined)
    components: set[str] = set()
    for part in parts:
        trimmed = re.split(r"\b(?:at|during|up to|through|by|until)\b", part)[0]
        canonical = _canonical_text(trimmed)
        if _tokens(canonical):
            components.add(canonical)
    return frozenset(components) if len(components) >= 2 else frozenset()


def _composite(
    *,
    measure: str,
    description: str,
    quote: str = "",
    use_quote: bool = False,
) -> tuple[bool, frozenset[str]]:
    components = _known_components(_canonical_text(measure or description))
    if description:
        components |= _known_components(_canonical_text(description))
    for raw in [measure, *_composite_sentences(description)]:
        components |= _parse_composite_phrase(raw)
    if use_quote and quote:
        components |= _known_components(_canonical_text(quote))
        components |= _parse_composite_phrase(quote)
    return bool(components), frozenset(components)


def _is_generic_composite(measure: str) -> bool:
    if "composite" not in measure.lower():
        return False
    return not _parse_composite_phrase(measure) and not _known_components(
        _canonical_text(measure)
    )


def metric_class(text: str) -> MetricClass:
    canonical = _canonical_text(text or "")
    for rule in _load("metrics.json")["rules"]:
        for phrase in rule["phrases"]:
            if _phrase_pattern(phrase, plural=True).search(canonical):
                return MetricClass(rule["class"])
    return MetricClass.UNKNOWN


def _resolve_metric(primary: str | None, fallback: str | None) -> MetricClass:
    metric = metric_class(primary) if primary and primary.strip() else MetricClass.UNKNOWN
    if metric is MetricClass.UNKNOWN and fallback and fallback.strip():
        metric = metric_class(fallback)
    return metric


def _prepare_timepoint_text(text: str) -> str:
    # Punctuation is kept: "30 days, 6 months" must not flip "6" into "6 days".
    normalised = unicodedata.normalize("NFKC", text or "").lower()
    normalised = _BASELINE.sub(" ", normalised)
    normalised = _ATTACHED_UNIT.sub(
        lambda m: f"{m.group(1)} {_ATTACHED_UNITS[m.group(2)]}", normalised
    )
    normalised = _HYPHEN_UNIT.sub(r"\1 ", normalised)
    normalised = _UNIT_ABBREVIATION.sub(lambda m: _UNIT_ALIASES[m.group(1)], normalised)
    normalised = _UNIT_COLON.sub(r"\1 ", normalised)
    return re.sub(r"\s+", " ", normalised).strip()


def _days(value: float, unit: str) -> int:
    if value <= 0:
        return 0
    days = int(value * _UNIT_FACTORS[unit] + 0.5)
    if unit == "hours":
        return max(1, days)
    return days


def _unit(token: str) -> str | None:
    if token in _UNIT_FACTORS:
        return token
    return _UNIT_SINGULAR.get(token)


def timepoint_days(text: str) -> list[int]:
    """Return one integer day offset per timepoint mentioned, in text order.

    Baseline and day 0 are ignored. A missing or unparseable timeframe yields an
    empty list. A number only binds to a unit that it is adjacent to, so
    "Phase 3, 12 months" is 12 months, not 3.
    """
    prepared = _prepare_timepoint_text(text)
    tokens = [(match.group(0), match.start()) for match in _TOKEN.finditer(prepared)]
    depth = 0
    paren_depth: list[int] = []
    for char in prepared:
        paren_depth.append(depth)
        if char == "(":
            depth += 1
        elif char == ")" and depth:
            depth -= 1
    bound: set[int] = set()
    found: list[tuple[int, int, bool]] = []

    def bind(index: int, unit: str) -> None:
        if index in bound:
            return
        bound.add(index)
        days = _days(float(tokens[index][0]), unit)
        if days > 0:
            found.append((tokens[index][1], days, paren_depth[tokens[index][1]] > 0))

    def scan(index: int, step: int) -> list[int]:
        chain: list[int] = []
        cursor = index + step
        expect_number = True
        first = True
        while 0 <= cursor < len(tokens):
            current = tokens[cursor][0]
            # "Weeks 12 (3 months) and 13": a unit-first list continues after
            # a parenthetical restatement. The parenthetical numbers are bound
            # by their own pass, so step over the group.
            if step > 0 and not first and current == "(":
                close = cursor + step
                while 0 <= close < len(tokens) and tokens[close][0] != ")":
                    close += step
                if 0 <= close < len(tokens):
                    cursor = close + step
                    continue
                break
            if expect_number:
                if not _NUMBER.fullmatch(current):
                    # Separators are only list glue after a number, never before
                    # the first one: "SF-36, week 12" must not bind 36 to weeks.
                    if current in _LIST_SEPARATORS and not first:
                        cursor += step
                        continue
                    break
                chain.append(cursor)
                expect_number = False
            elif current in _LIST_SEPARATORS:
                expect_number = True
            else:
                break
            first = False
            cursor += step
        return chain

    # "12 months": a number directly followed by its unit.
    for index in range(len(tokens) - 1):
        unit = _unit(tokens[index + 1][0])
        if unit and _NUMBER.fullmatch(tokens[index][0]):
            bind(index, unit)

    # "weeks 4, 8, and 12": a unit introducing a list. A unit that already has a
    # number before it ("24 weeks") belongs to that number, not to a new list.
    for index, (token, _) in enumerate(tokens):
        unit = _unit(token)
        if not unit or (index > 0 and _NUMBER.fullmatch(tokens[index - 1][0])):
            continue
        for number_index in scan(index, 1):
            bind(number_index, unit)

    # "3, 6 and 12 months": a list leading into a unit.
    for index, (token, _) in enumerate(tokens):
        unit = _unit(token)
        if not unit:
            continue
        chain = scan(index, -1)
        if not chain:
            continue
        chain.reverse()
        # "Phase 3, 12 months" / "Visit 3 (week 12)": an unlabelled leading
        # number is dropped unless a timepoint cue (or nothing) precedes it.
        while (
            chain
            and chain[0] > 0
            and _WORD.fullmatch(tokens[chain[0] - 1][0])
            and tokens[chain[0] - 1][0] not in _TIME_CUES
        ):
            chain.pop(0)
        for number_index in chain:
            bind(number_index, unit)

    days: list[int] = []
    previous_parenthetical = False
    for _, value, parenthetical in sorted(found):
        if days:
            # Exact restatements are always one timepoint.
            if value == days[-1]:
                # The flag belongs to the kept element; skipped items must not
                # leak it onto a later distinct timepoint.
                continue
            # Only a parenthetical restatement ("24 weeks (6 months)") may be
            # within 10% but not equal. Distinct listed timepoints such as
            # "Months 11 and 12" must both survive.
            if (
                abs(value - days[-1]) <= 0.10 * days[-1]
                and (parenthetical or previous_parenthetical)
            ):
                continue
        days.append(value)
        previous_parenthetical = parenthetical
    return days


# A paper names the statistical analysis beside the measure ("time 100 m test (Friedman comparison across groups)").
# That says how the outcome was analysed, not a different measure, so restatement comparison drops it. Only text made
# entirely of analysis vocabulary is dropped: a comparison that names another measure ("weight vs baseline", "pain on
# movement vs pain at rest"), a comparator ("response rate vs placebo") or a scale ("(Friedman Ataxia Rating Scale)")
# changes what was measured and is kept.
_STAT_NAME = re.compile(
    r"\b(?:friedman|wilcoxon(?:[\s-]+(?:signed[\s-]+rank|rank[\s-]+sum))?|mann[\s-]+whitney(?:\s+u)?|"
    r"kruskal[\s-]+wallis|ancova|anova|t[\s-]?test|chi[\s-]?squared?|fisher(?:'s)?(?:\s+exact)?|mcnemar|"
    r"log[\s-]?rank|kaplan[\s-]?meier)\b",
    re.IGNORECASE,
)
_ANALYSIS_TRIGGER = re.compile(r"\b(?:comparisons?|compared|versus|vs)\b\.?", re.IGNORECASE)
_ANALYSIS_VOCABULARY = frozenset(
    {"statisticaltest", "comparison", "comparisons", "compared", "to", "with", "against", "versus", "vs", "across",
     "between", "among", "of", "group", "groups", "arm", "arms", "cohort", "cohorts", "each", "other", "all", "the",
     "and", "test", "tests", "analysis", "p", "value", "values", "paired", "unpaired",
     "repeated", "measures"}
)


_ARM_WORDS = frozenset({"group", "groups", "arm", "arms", "cohort", "cohorts"})
_NUMBER_WORDS = frozenset({"one", "two", "three", "four", "five", "six", "i", "ii", "iii", "iv"})


def _is_analysis(text: str) -> bool:
    marked = _STAT_NAME.sub(" statisticaltest ", text.lower())
    marked = re.sub(r"\b(?:one|two)[\s-]+way\b", " analysis ", marked)
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?", marked)
    if not words or not (_ANALYSIS_TRIGGER.search(marked) or "statisticaltest" in words):
        return False
    # A group, arm or cohort followed by a label ("vs Group B", "Group A vs. Group C", "arm 1") names the arms being
    # compared, which says which report this is, not how it was analysed. Without a label ("comparison across groups")
    # it is plain analysis vocabulary.
    for w, nxt, after in zip(words, words[1:], [*words[2:], ""]):
        p_value = nxt == "p" and (after == "value" or after[:1].isdigit())
        if w in _ARM_WORDS and not p_value and (len(nxt) == 1 or nxt[0].isdigit() or nxt in _NUMBER_WORDS):
            return False
        if nxt in _ARM_WORDS and w == "test":  # "vs test group" names an arm
            return False
    # P-values ("Friedman, p = 0.003") are numbers; on their own ("week 12 vs 24") they compare timepoints, which is
    # not an analysis annotation.
    labelled = "statisticaltest" in words or bool(_ARM_WORDS & set(words))
    return all(w in _ANALYSIS_VOCABULARY or (labelled and w[0].isdigit()) for w in words)


def strip_analysis(measure: str) -> str:
    """The measure without a trailing or parenthesised analysis annotation; unchanged when unsure."""
    text = re.sub(
        r"\(([^()]*)\)", lambda m: " " if _is_analysis(m.group(1)) else m.group(0), measure
    )
    starts = sorted({m.start() for m in (*_STAT_NAME.finditer(text), *_ANALYSIS_TRIGGER.finditer(text))})
    for start in starts:
        if _is_analysis(text[start:]):
            text = text[:start]
            break
    return text.strip() or measure


def _restatement_text(measure: str, definitions: dict[str, str]) -> str:
    return _canonical_text(_expand_inline_acronyms(strip_analysis(measure).replace("/", " slash "), definitions))


def _make_outcome(
    *,
    source_id: str,
    side: str,
    role: str,
    raw: str,
    text: str,
    metric: MetricClass,
    timepoint: int | None,
    is_composite: bool,
    components: frozenset[str],
    kind: str = "endpoint",
    time_frame: str = "",
    restatement_text: str = "",
) -> CanonicalOutcome:
    return CanonicalOutcome(
        source_id=source_id,
        side=side,
        role=role,
        raw=raw,
        text=text,
        tokens=_tokens(text),
        metric_class=metric,
        timepoint_days=timepoint,
        is_composite=is_composite,
        components=components,
        kind=kind,
        time_frame=time_frame,
        restatement_text=restatement_text,
    )


# A registered "measure" that names only the role or kind of endpoint ("Composite Safety
# Endpoint", "Primary Efficacy Endpoint") carries no measure content; the description does.
_GENERIC_MEASURE = frozenset(
    {
        "primary",
        "secondary",
        "co",
        "composite",
        "safety",
        "efficacy",
        "effectiveness",
        "endpoint",
        "end",
        "point",
        "outcome",
        "measure",
    }
)


def _is_generic_measure(measure: str) -> bool:
    tokens = _tokens(_canonical_text(measure))
    return bool(tokens) and tokens <= _GENERIC_MEASURE


def canonicalize_registered(
    o: RegisteredOutcome,
    acronym_definitions: Mapping[str, str] | None = None,
) -> tuple[CanonicalOutcome, ...]:
    measure = o.measure.strip()
    description = o.description.strip()
    # Description is a fallback only: the registered measure is what the trial
    # promised, and descriptions often restate statistical analysis plans. A
    # measure that is a bare role/kind label ("Composite Safety Endpoint") is
    # the exception — it names nothing, so the description is the measure.
    source = measure or description
    if description and _is_generic_measure(measure):
        source = description
    definitions = _merge_acronym_definitions(
        _inline_acronym_definitions(measure, description),
        acronym_definitions,
    )
    text = _canonical_text(_expand_inline_acronyms(source, definitions))
    is_composite, components = _composite(measure=measure, description=description)
    metric = _resolve_metric(measure, description)
    timepoints: list[int | None] = list(timepoint_days(o.time_frame)) or [None]
    return tuple(
        _make_outcome(
            source_id=o.id,
            side="registered",
            role=o.role,
            raw=source,
            text=text,
            metric=metric,
            timepoint=timepoint,
            is_composite=is_composite,
            components=components,
            time_frame=o.time_frame,
            restatement_text=_restatement_text(source, definitions),
        )
        for timepoint in timepoints
    )


def canonicalize_reported(
    o: AlignedOutcome,
    index: int,
    acronym_definitions: Mapping[str, str] | None = None,
) -> CanonicalOutcome:
    measure = o.outcome.measure.strip()
    definitions = _merge_acronym_definitions(
        _inline_acronym_definitions(measure, o.outcome.quote or ""),
        acronym_definitions,
    )
    text = _canonical_text(_expand_inline_acronyms(measure, definitions))
    is_composite, components = _composite(
        measure=measure,
        description="",
        quote=o.outcome.quote,
        use_quote=_is_generic_composite(measure),
    )
    days = timepoint_days(o.outcome.timepoint_raw or "")
    return _make_outcome(
        source_id=f"R{index}",
        side="reported",
        role=o.outcome.reported_role,
        raw=measure,
        text=text,
        metric=_resolve_metric(o.outcome.metric, measure),
        # A reported outcome is measured at the latest stated timepoint.
        timepoint=max(days) if days else None,
        is_composite=is_composite,
        components=components,
        kind=o.outcome.kind,
        restatement_text=_restatement_text(measure, definitions),
    )


@lru_cache(maxsize=None)
def _term_pattern(term: str) -> re.Pattern[str]:
    words = term.split()
    body = [re.escape(word) for word in words]
    body[-1] += "" if words[-1].endswith("s") else "s?"
    return re.compile(r"(?<![a-z0-9])" + r"\s+".join(body) + r"(?![a-z0-9])")


def _spans(text: str, terms: tuple[str, ...] | list[str]) -> list[tuple[int, int]]:
    return [match.span() for term in terms for match in _term_pattern(term).finditer(text)]


def _term_words(terms: list[str] | tuple[str, ...]) -> frozenset[str]:
    return frozenset(word for term in terms for word in term.split())


def _coordinated_opposites(
    text: str, own_spans: list[tuple[int, int]], own: list[str], other: list[str]
) -> bool:
    """True when a side names both concepts: "major or minor bleeding".

    Only a modifier of `other` that sits directly before an `own` span through
    "and"/"or"/"/" counts. Shared clinical context ("cardiovascular disease",
    "type 2 diabetes", "high-risk patients") is not a word difference and must
    never disable the conflict vetoes.
    """
    own_words = _term_words(own)
    for start, _end in own_spans:
        before = text[:start]
        for other_term in other:
            for word in _term_words([other_term]) - own_words:
                if word in _stopwords():
                    continue
                if re.search(
                    r"(?<![a-z0-9])" + re.escape(word) + r"\s+(?:and|or|/)\s+$",
                    before,
                ):
                    return True
    return False


def _exclusive(text: str, own: list[str], other: list[str]) -> bool:
    """True when the text carries `own` and only `own`, never `other`.

    "serious adverse events" is serious-AE-only even though "adverse event" is a
    substring of it. A side that explicitly coordinates both concepts ("Major
    or minor bleeding") is not exclusive to either.
    """
    own_spans = _spans(text, own)
    if not own_spans:
        return False
    if any(
        not any(own_start <= start and end <= own_end for own_start, own_end in own_spans)
        for start, end in _spans(text, other)
    ):
        return False
    return not _coordinated_opposites(text, own_spans, own, other)


def conflict(a: CanonicalOutcome, b: CanonicalOutcome) -> str | None:
    """Return the name of the first veto rule that fires, else None."""
    for rule in _load("conflicts.json")["rules"]:
        terms_a, terms_b = rule["a"], rule["b"]
        if (
            _exclusive(a.text, terms_a, terms_b) and _exclusive(b.text, terms_b, terms_a)
        ) or (
            _exclusive(a.text, terms_b, terms_a) and _exclusive(b.text, terms_a, terms_b)
        ):
            return rule["name"]
    return None


def is_component_of(composite: CanonicalOutcome, part: CanonicalOutcome) -> bool:
    if not composite.is_composite or not composite.components:
        return False
    for component in composite.components:
        component_tokens = _tokens(component)
        if component_tokens <= part.tokens:
            return True
        if _token_f1(component_tokens, part.tokens) >= 0.85:
            return True
    return False
