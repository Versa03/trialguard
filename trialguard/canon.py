"""FR-5: canonical text, timepoints, metric classes, composites and conflict vetoes.

Everything here is pure Python. Text is canonicalised once per outcome; the
matcher only ever sees `text`, `tokens`, `metric_class`, `timepoint_days` and
the composite fields.
"""

from __future__ import annotations

import json
import re
import unicodedata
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

_UNIT_FACTORS = {"h": 1 / 24, "d": 1.0, "w": 7.0, "m": 30.44, "y": 365.0}
_UNIT_AFTER_NUMBER = re.compile(
    r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*(hours?|hrs?|days?|weeks?|months?|years?)"
)
_UNIT_BEFORE_NUMBER = re.compile(
    r"(?<![a-z0-9])(hours?|hrs?|days?|weeks?|months?|years?)\s+(\d+(?:\.\d+)?)"
)
_TIMEPOINT_CUE = re.compile(
    r"(?<![a-z0-9])(?:up to|at|after|by|until|during|from|between|within|"
    r"throughout|over|for|in|of|on)(?![a-z0-9])"
)
_BASELINE = re.compile(r"(?<![a-z0-9])baselines?(?![a-z0-9])")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_REPEATED_WORD = re.compile(r"(?<![a-z0-9])([a-z0-9]+)(?:\s+\1)+(?![a-z0-9])")


@lru_cache(maxsize=None)
def _load(name: str) -> Any:
    return json.loads(resources.files(_DATA_PACKAGE).joinpath(name).read_text(encoding="utf-8"))


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    words = [re.escape(word) for word in phrase.split()]
    return re.compile(r"(?<![a-z0-9])" + r"\s+".join(words) + r"(?![a-z0-9])")


@lru_cache(maxsize=None)
def _ordered(mapping_items: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
    # Longest phrase first so "ldl c" is expanded before the bare "ldl".
    return tuple(sorted((key for key, _ in mapping_items), key=lambda key: (-len(key), key)))


def _apply_phrases(text: str, mapping: dict[str, str]) -> str:
    for phrase in _ordered(tuple(mapping.items())):
        text = _phrase_pattern(phrase).sub(mapping[phrase], text)
    return text


def _collapse_repeats(text: str) -> str:
    while True:
        collapsed = _REPEATED_WORD.sub(r"\1", text)
        if collapsed == text:
            return text
        text = collapsed


def _canonical_text(text: str) -> str:
    data = _load("synonyms.json")
    normalised = unicodedata.normalize("NFKC", text).lower().replace("%", " percent ")
    normalised = re.sub(r"[^a-z0-9]+", " ", normalised)
    normalised = _apply_phrases(normalised, data["acronyms"])
    normalised = _apply_phrases(normalised, data["spellings"])
    normalised = _apply_phrases(normalised, data["synonyms"])
    normalised = _collapse_repeats(normalised)
    return re.sub(r"\s+", " ", normalised).strip()


@lru_cache(maxsize=None)
def _stopwords() -> frozenset[str]:
    return frozenset(_load("synonyms.json")["stopwords"])


@lru_cache(maxsize=None)
def _singular_exceptions() -> frozenset[str]:
    return frozenset(_load("synonyms.json")["singular_exceptions"])


def _singular(word: str) -> str:
    if word in _singular_exceptions():
        return word
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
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


def _parse_composite_phrase(raw: str) -> frozenset[str]:
    low = unicodedata.normalize("NFKC", raw).lower()
    match = re.search(r"\bcomposite\b(.*)", low)
    if not match:
        return frozenset()
    tail = re.sub(r"^[^a-z]+", " ", match.group(1))
    words = tail.split()
    leading = {
        "endpoint", "outcome", "measure", "efficacy", "safety", "of", "including",
        "consisting", "defined", "as", "the", "a", "an", "was", "were",
    }
    while words and words[0] in leading:
        words.pop(0)
    parts = re.split(r"\s*(?:,|;|/|\+|&|\band\b)\s*", " ".join(words))
    components: set[str] = set()
    for part in parts:
        trimmed = re.split(r"\b(?:at|during|up to|through|by|until)\b", part)[0]
        canonical = _canonical_text(trimmed)
        if _tokens(canonical):
            components.add(canonical)
    return frozenset(components) if len(components) >= 2 else frozenset()


def _composite(text: str, raw: str) -> tuple[bool, frozenset[str]]:
    components: set[str] = set()
    for phrase, parts in _load("composites.json").items():
        if _phrase_pattern(phrase).search(text):
            components.update(_canonical_text(part) for part in parts)
    components.update(_parse_composite_phrase(raw))
    return bool(components), frozenset(components)


def metric_class(text: str) -> MetricClass:
    canonical = _canonical_text(text or "")
    for rule in _load("metrics.json")["rules"]:
        for phrase in rule["phrases"]:
            if _phrase_pattern(phrase).search(canonical):
                return MetricClass(rule["class"])
    return MetricClass.UNKNOWN


def _prepare_timepoint_text(text: str) -> str:
    normalised = unicodedata.normalize("NFKC", text or "").lower()
    normalised = _BASELINE.sub(" ", normalised)
    normalised = re.sub(r"[^a-z0-9]+", " ", normalised)
    normalised = re.sub(r"\s+", " ", normalised).strip()
    # "day 28" and "week 52" are the same shape as "28 days" once flipped.
    return _UNIT_BEFORE_NUMBER.sub(lambda m: f"{m.group(2)} {m.group(1)}", normalised)


def _days(value: float, unit: str) -> int:
    return int(value * _UNIT_FACTORS[unit[0]] + 0.5)


def timepoint_days(text: str) -> list[int]:
    """Return one integer day offset per timepoint mentioned, in text order.

    Baseline is ignored. A missing or unparseable timeframe yields an empty list.
    """
    prepared = _prepare_timepoint_text(text)
    days: list[int] = []
    previous_end = 0
    for match in _UNIT_AFTER_NUMBER.finditer(prepared):
        window = prepared[previous_end:match.start()]
        cues = list(_TIMEPOINT_CUE.finditer(window))
        if cues:
            window = window[cues[-1].end():]
        for number in [*_NUMBER.findall(window), match.group(1)]:
            days.append(_days(float(number), match.group(2)))
        previous_end = match.end()
    return list(dict.fromkeys(days))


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
    )


def canonicalize_registered(o: RegisteredOutcome) -> tuple[CanonicalOutcome, ...]:
    measure = o.measure.strip()
    # Description is a fallback only: the registered measure is what the trial
    # promised, and descriptions often restate statistical analysis plans.
    source = measure or o.description.strip()
    text = _canonical_text(source)
    is_composite, components = _composite(text, f"{o.measure} {o.description}")
    timepoints: list[int | None] = list(timepoint_days(o.time_frame)) or [None]
    return tuple(
        _make_outcome(
            source_id=o.id,
            side="registered",
            role=o.role,
            raw=source,
            text=text,
            metric=metric_class(source),
            timepoint=timepoint,
            is_composite=is_composite,
            components=components,
        )
        for timepoint in timepoints
    )


def canonicalize_reported(o: AlignedOutcome, index: int) -> CanonicalOutcome:
    measure = o.outcome.measure.strip()
    text = _canonical_text(measure)
    is_composite, components = _composite(text, measure)
    days = timepoint_days(o.outcome.timepoint_raw or "")
    return _make_outcome(
        source_id=f"R{index}",
        side="reported",
        role=o.outcome.reported_role,
        raw=measure,
        text=text,
        metric=metric_class(o.outcome.metric or measure),
        # Reported outcomes are not split; keep the first mentioned timepoint.
        timepoint=days[0] if days else None,
        is_composite=is_composite,
        components=components,
    )


@lru_cache(maxsize=None)
def _term_pattern(term: str) -> re.Pattern[str]:
    raw_words = term.split()
    words = [re.escape(word) for word in raw_words]
    words[-1] += "" if raw_words[-1].endswith("s") else "s?"
    body = r"\s+".join(words)
    return re.compile(r"(?<![a-z0-9])" + body + r"(?![a-z0-9])")


def _has(text: str, terms: tuple[str, ...] | list[str]) -> bool:
    return any(_term_pattern(term).search(text) for term in terms)


def _strip_terms(text: str, terms: tuple[str, ...] | list[str]) -> str:
    for term in terms:
        text = _term_pattern(term).sub(" ", text)
    return text


def _veto(a_text: str, b_text: str, terms_a: list[str], terms_b: list[str]) -> bool:
    if not _has(a_text, terms_a):
        return False
    # Stripping A terms keeps "serious adverse event" from also counting as the
    # plain "adverse event" on the other side of the contrast.
    return _has(_strip_terms(b_text, terms_a), terms_b)


def conflict(a: CanonicalOutcome, b: CanonicalOutcome) -> str | None:
    """Return the name of the first veto rule that fires, else None."""
    for rule in _load("conflicts.json")["rules"]:
        terms_a, terms_b = rule["a"], rule["b"]
        if _veto(a.text, b.text, terms_a, terms_b) or _veto(b.text, a.text, terms_a, terms_b):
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
