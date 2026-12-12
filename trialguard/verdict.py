"""FR-6 deterministic verdict engine: pooled Hungarian matching of registered vs reported outcomes.

No LLM and no network. Given the same canonical outcomes and embeddings, the output is byte-identical.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from scipy.optimize import linear_sum_assignment

from trialguard import canon
from trialguard.models import CanonicalOutcome, Category, Decision, MetricClass, ScoreTrace

LEXICAL_WEIGHT = 0.45
COSINE_WEIGHT = 0.55
MATCH_THRESHOLD = 0.58
TIMEPOINT_TOLERANCE = 0.10
TIMEPOINT_SAME = 0.15
TIMEPOINT_ONE_SIDE_SILENT = 0.05
METRIC_SAME = 0.10
ROLE_SAME = 0.08
# Floats are rounded before assignment so that last-bit noise from ONNX/BLAS cannot flip a tie.
PRECISION = 6

MAJOR = {
    Category.PRIMARY_DEMOTED,
    Category.SECONDARY_PROMOTED,
    Category.MISSING_PRIMARY,
    Category.NEW_PRIMARY,
}

# How an outcome is summarised, not what was measured. Left in, it makes "change from baseline in pain score"
# and "change from baseline in depression score" look alike to both the token overlap and the embedding.
PARTICIPLE = r"(?:with|who (?:had|experienced)|experiencing|achieving|reporting|developing|having|requiring)"
FRAMING = re.compile(
    r"\b(?:mean |median |percent(?:age)? |absolute |relative )?change (?:from baseline )?"
    r"(?:(?:to|at) (?:week|month|day|year)s? \d+ )?(?:in |of )?"
    r"|\bfrom baseline(?: (?:to|at) (?:week|month|day|year)s? \d+)?\b"
    r"|\b(?:number|proportion|percent(?:age)?|incidence|occurrence|frequency) of "
    rf"(?:participants|patients|subjects|people|individuals)?(?: {PARTICIPLE})?"
    r"|(?<!heart )(?<!respiratory )(?<!filtration )(?<!clearance )(?<!flow )(?<!pulse )\brate of "
    rf"(?:participants|patients|subjects)?(?: {PARTICIPLE})?"
    r"|\btime to (?:first )?"
    r"|\bfrom randomi[sz]ation(?: to (?:the )?(?:first )?(?:occurrence of )?)?"
    rf"|\b(?:participants|patients|subjects) {PARTICIPLE}\b"
    r"|\b(?:mean|median)\b"
)
FRAMING_TOKENS = frozenset(
    {"mean", "median", "change", "baseline", "number", "proportion", "percentage", "percent", "incidence",
     "occurrence", "frequency", "participants", "patients", "subjects", "people", "individuals", "time", "first",
     "patient", "participant", "subject", "individual", "person", "randomisation", "randomization", "occurrence",
     "score", "scores", "scale", "scales", "index", "level", "levels", "value", "values",
     "experiencing", "achieving", "reporting", "developing", "having", "requiring",
     "from", "in", "of", "with", "who", "had", "experienced", "at", "to", "the", "a", "an", "by", "for", "and", "or"}
)


# Qualifiers shared by unrelated events ("non-fatal MI" vs "non-fatal stroke"): overlap in these alone is not
# evidence of the same measure. Opposite qualifiers on one measure are the FR-5 conflict rules' job.
MODIFIERS = frozenset(
    {"nonfatal", "fatal", "serious", "nonserious", "severe", "mild", "moderate", "total", "acute", "chronic",
     "major", "minor", "any", "all", "overall", "new", "recurrent", "first", "incident", "clinical", "clinically",
     "significant", "symptomatic", "asymptomatic", "confirmed", "documented", "cumulative", "non"}
)
CONNECTIVES = frozenset({"in", "of", "at", "to", "for", "with", "from", "by", "on", "over", "during", "and", "or", "the"})
UNIT = r"(?:hours?|hrs?|days?|weeks?|wks?|months?|mos?|years?|yrs?)"
NUM = r"\d+(?:\.\d+)?"
NUM_LIST = rf"{NUM}(?:\s*(?:,|and|or|&|to|-)\s*{NUM})*"
# Canonical text drops commas ("months 3 6"), so a bare space may separate listed numbers, but not a number that
# starts the measure itself ("week 12 6 minute walk distance").
UNIT_FIRST_LIST = rf"{NUM}(?:\s*(?:,|and|or|&|to|-)?\s*{NUM}(?!\s*-?\s*(?!(?:and|or|in|of|at|to)\b)[a-z]))*"
AFTER_EVENT = (
    r"(?:post[- ]?|after )(?:randomi[sz]ation|baseline|dos(?:e|ing)|treatment|surgery|operation|operative(?:ly)?|op"
    r"|infusion|injection|intervention|procedure|partum|delivery|discharge|transplant(?:ation)?|enrol?ment)\b"
)
# Timepoints are compared through timepoint_days; left in the measure text they make two different measures
# share words, and stripping bare digits instead would merge thresholds such as "PASI 75" and "PASI 90".
TIMEPOINT = re.compile(
    rf"\b(?:(?:at|to|over|through|by|after|within|during|until|up to)\s+)?"
    rf"(?:visits?\s*\d+|{UNIT}\s*{UNIT_FIRST_LIST}|{NUM_LIST}[\s-]*{UNIT}\b(?:\s*{AFTER_EVENT})?)"
    r"|\b(?:follow[- ]?up|baseline)\b"
)


# CT.gov lists one outcome per arm ("Time-trials (Experimental Group)"); the arm names the comparison, not the measure.
ARM_LABEL = re.compile(
    r"\b(?:experimental|placebo|sham|control|treatment|intervention|active|comparator)\s+(?:group|arm|cohort)s?\b"
)
# On the registry's raw text an arm label is a qualifier set apart from the measure ("Pain (Placebo Group)",
# "Pain - placebo arm", "Pain in the placebo group"), never a leading noun phrase ("Active arm elevation").
ARM_QUALIFIER = re.compile(
    r"(?:[(\[]\s*|[-\u2013\u2014:,;]\s*|\b(?:in|for)\s+(?:the\s+)?)"
    r"(?:experimental|placebo|sham|control|treatment|intervention|active|comparator)\s+(?:group|arm|cohort)s?\b",
    re.IGNORECASE,
)


# A time trial is a timed effort over a set distance, which a paper words as "time to complete 50 m swimming test".
# "time" and "time to" are framing, so the two share no scoring token and no embedding could ever match them. One
# shared concept token joins them, and only when the report names a distance: "time to complete questionnaire",
# "complete response" or "walking test" share no such token and stay apart.
TIMED_TRIAL = re.compile(
    r"\btime trials?\b"
    r"|\btime to complete(?: the| a| an)? \d+ ?(?:m|km|meters?|metres?|yards?|miles?)\b"
    r"(?: (?:[a-z]+ ){0,2}(?:test|trial|race))?"
)


# Papers often name the statistical analysis beside the measure ("time 100 m test (Friedman comparison across
# groups)", "time 100 m test compared to personal best (Group A vs. Personal Record)"). That describes how the
# outcome was analysed, not a different measure, so restatement comparison drops it. Test names are removed only
# inside a parenthetical or a comparison clause, so a measure literally named after a test ("Friedman score")
# keeps its name.
STATISTICAL_TEST = (
    r"(?:friedman|wilcoxon|mann[\s-]+whitney|kruskal[\s-]+wallis|ancova|anova|t[\s-]?test|"
    r"chi[\s-]?squared?|fisher(?:'s)?(?: exact)? test|mcnemar|spearman(?:'s)?(?: rank)? correlation|"
    r"pearson(?:'s)?(?: rank)? correlation|log[\s-]?rank|kaplan[\s-]?meier|"
    r"(?:cox|linear|logistic|poisson)(?: proportional hazards)?(?: regression| model))"
)
ANALYSIS_PARENTHETICAL = re.compile(
    rf"\([^()]*\b(?:{STATISTICAL_TEST}|comparisons?|compared|versus|vs)\b[^()]*\)", re.IGNORECASE
)
ANALYSIS_CLAUSE = re.compile(
    rf"\b(?:{STATISTICAL_TEST}\s+)?comparisons? (?:across|between|among|of)\b.*$"
    r"|\bcompared (?:to|with|against)\b.*$"
    r"|\bversus\b.*$"
    r"|\bvs\.?\b.*$",
    re.IGNORECASE,
)
# Restatement compares what was measured, not how it was phrased: "time to complete 100 m swimming test" and
# "time 100 m test" are one measure. The distance survives as its own tokens, so 50 m and 100 m stay apart.
DISTANCE_UNIT = {
    "km": "km", "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "yard": "yd", "yards": "yd", "mile": "mi", "miles": "mi",
}
COMPARISON_TIMED_TRIAL = re.compile(
    r"\btime trials?\b"
    r"|\btime(?: to complete)?(?: (?:the|a|an))? (?P<num>\d+(?:\.\d+)?) ?"
    r"(?P<unit>km|m|kilometers?|kilometres?|meters?|metres?|yards?|miles?)\b"
)
# Words that only say what kind of thing was measured; two reports sharing nothing but these are not one measure.
GENERIC_MEASURE_TOKENS = frozenset(
    {"test", "tests", "trial", "trials", "race", "races", "timedtrial", "score", "scores", "level", "levels",
     "value", "values", "result", "results", "measure", "measures", "outcome", "outcomes", "group", "groups"}
)
# Dropped as stopwords when matching, but they separate two measures ("pause before shock" vs "pause after
# shock"), so restatement comparison keeps them.
RELATIONAL_WORDS = frozenset(
    {"before", "after", "during", "with", "without", "prior", "pre", "post", "until", "versus", "vs"}
)


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


def matching_text(text: str) -> str:
    """The measure itself: framing and timepoint phrases removed, the original kept if nothing is left."""
    words = ARM_LABEL.sub(" ", TIMEPOINT.sub(" ", FRAMING.sub(" ", text))).split()
    while words and words[0] in CONNECTIVES:
        words.pop(0)
    while words and words[-1] in CONNECTIVES:
        words.pop()
    return " ".join(words) or text


def measure_tokens(o: CanonicalOutcome) -> frozenset[str]:
    """Tokens naming what was measured: no framing and no timepoint phrase, numbers that are part of it kept."""
    return canon._tokens(matching_text(TIMED_TRIAL.sub(" timedtrial ", o.text))) - FRAMING_TOKENS


def scoring_tokens(o: CanonicalOutcome) -> frozenset[str]:
    """Measure tokens, minus "rate" when it was only the framing in "rate of X" (but kept in "heart rate")."""
    tokens = measure_tokens(o)
    if "rate" in tokens and "rate" not in matching_text(o.text).split():
        tokens = tokens - {"rate"}
    return tokens or o.tokens


def lexical_f1(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    heads_a, heads_b = a - MODIFIERS, b - MODIFIERS
    if heads_a and heads_b and not heads_a & heads_b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))


def timepoints_agree(a: int, b: int) -> bool:
    return abs(a - b) <= TIMEPOINT_TOLERANCE * max(a, b)


def timepoint_bonus(reg: CanonicalOutcome, rep: CanonicalOutcome) -> float:
    """+0.05 whenever either side is silent, including both: silence is not evidence of a change."""
    if reg.timepoint_days is None or rep.timepoint_days is None:
        return TIMEPOINT_ONE_SIDE_SILENT
    return TIMEPOINT_SAME if timepoints_agree(reg.timepoint_days, rep.timepoint_days) else 0.0


def known_metric(o: CanonicalOutcome) -> bool:
    return o.metric_class is not MetricClass.UNKNOWN


def metric_bonus(reg: CanonicalOutcome, rep: CanonicalOutcome) -> float:
    return METRIC_SAME if known_metric(reg) and reg.metric_class is rep.metric_class else 0.0


def role_bonus(reg: CanonicalOutcome, rep: CanonicalOutcome) -> float:
    return ROLE_SAME if rep.role in ("primary", "secondary") and reg.role == rep.role else 0.0


BELOW = r"(?:<=|\u2264|<|at most|less than|below)"
ABOVE = r"(?:>=|\u2265|>|at least|greater than|more than|above)"
DURATION = r"(?:{UNIT}|minutes?|mins?|seconds?|secs?|h)".format(UNIT=UNIT)
CUTOFF = re.compile(rf"({BELOW}|{ABOVE})\s*({NUM})(?!\d)(?!\.\d)(?![\s-]*{DURATION}\b)")
BELOW_RE = re.compile(BELOW)
NAMED_CUTOFF = re.compile(
    rf"\b(pasi|acr|easi|asas|grade)[\s-]*(\d+(?:\s*(?:/|-|\u2013|to|or|and)\s*\d+\b(?![\s-]*{DURATION}\b))*)\b"
)
DIRECTIONS = frozenset({"below", "above"})


def cutoffs(o: CanonicalOutcome) -> dict[str, frozenset[float]]:
    """Explicit thresholds in the raw text, by family: comparator cutoffs ("< 7.0%") and named levels (PASI 75)."""
    raw = o.raw.lower()
    found: dict[str, set[float]] = {}
    for comparator, value in CUTOFF.findall(raw):
        direction = "below" if BELOW_RE.fullmatch(comparator) else "above"
        found.setdefault(direction, set()).add(float(value))
    for family, values in NAMED_CUTOFF.findall(raw):
        found.setdefault(family, set()).update(float(v) for v in re.findall(r"\d+", values))
    return {k: frozenset(v) for k, v in found.items()}


def threshold_conflict(reg: CanonicalOutcome, rep: CanonicalOutcome) -> str | None:
    """PASI 75 vs PASI 90, HbA1c < 7% vs < 6.5%, grade 3 vs grade 4: the same kind of cutoff with different values.

    Incidental numbers (95% CI, SF-36 v2, doses, age bands, scale ranges) are not cutoffs and never veto. Named
    levels (PASI, ACR, EASI, ASAS, grade) must match exactly. Comparator cutoffs are compared per direction, and one
    side may carry extra ones (a restatement in other units, a second cutoff in the same direction): only sets where
    neither contains the other veto. Known trade-off: "< 7% or < 6.5%" vs "< 6.5%" does not veto. A baseline
    qualifier in the other direction ("HbA1c >= 8% at baseline") is keyed apart and cannot mask a "< 8%" switch.
    Cutoffs only in opposite directions (< 7% vs >= 7%) veto. Level lists ("grade 3-4", "PASI 75/90") read every
    level. Unit conversions with no shared value (LDL < 70 mg/dL vs < 1.8 mmol/L) veto.
    """
    a, b = cutoffs(reg), cutoffs(rep)
    if a.keys() & DIRECTIONS and b.keys() & DIRECTIONS and not a.keys() & b.keys() & DIRECTIONS:
        return "different_threshold"
    for family in a.keys() & b.keys():
        if family in ("below", "above"):
            if not (a[family] <= b[family] or b[family] <= a[family]):
                return "different_threshold"
        elif a[family] != b[family]:
            return "different_threshold"
    return None


def score_pair(reg: CanonicalOutcome, rep: CanonicalOutcome, cosine: float) -> ScoreTrace:
    lex = round(lexical_f1(scoring_tokens(reg), scoring_tokens(rep)), PRECISION)
    cos = round(float(cosine), PRECISION)
    base = round(LEXICAL_WEIGHT * lex + COSINE_WEIGHT * cos, PRECISION)
    tp, mt, rl = timepoint_bonus(reg, rep), metric_bonus(reg, rep), role_bonus(reg, rep)
    return ScoreTrace(
        lexical_f1=lex,
        cosine=cos,
        base=base,
        timepoint_bonus=tp,
        metric_bonus=mt,
        role_bonus=rl,
        total=round(base + tp + mt + rl, PRECISION),
        vetoed_by=canon.conflict(reg, rep) or threshold_conflict(reg, rep),
    )


def matchable(trace: ScoreTrace) -> bool:
    return trace.vetoed_by is None and trace.base >= MATCH_THRESHOLD


def metric_changed(reg: CanonicalOutcome, rep: CanonicalOutcome) -> bool:
    return known_metric(reg) and known_metric(rep) and reg.metric_class is not rep.metric_class


def _analysis_free(text: str) -> str:
    """The measure with the analysis annotation removed; test names only inside a parenthetical or comparison
    clause, so a measure named after a test is left whole."""
    return ANALYSIS_CLAUSE.sub(" ", ANALYSIS_PARENTHETICAL.sub(" ", text))


def _timed_trial_detail(match: re.Match[str]) -> str:
    if match.group("num") is None:
        return " timedtrial "
    return f" timedtrial {match.group('num')} {DISTANCE_UNIT[match.group('unit')]} "


def _comparison_words(o: CanonicalOutcome) -> tuple[str, ...]:
    """Ordered content words for deciding whether two reports state the same measure.

    The raw text is used because canonicalisation drops parentheses, and the analysis annotation lives there.
    """
    text = canon._canonical_text(_analysis_free(o.raw))
    text = COMPARISON_TIMED_TRIAL.sub(_timed_trial_detail, text)
    stop = canon._stopwords() - RELATIONAL_WORDS
    return tuple(
        word
        for word in (canon._singular(token) for token in matching_text(text).split())
        if word and word not in stop and word not in FRAMING_TOKENS
    )


def comparison_tokens(o: CanonicalOutcome) -> frozenset[str]:
    return frozenset(_comparison_words(o))


def _contrastive_qualifiers() -> frozenset[str]:
    """Words that separate two measures in the conflict rules ("systolic", "serious", "fatal"...).

    A report that silently drops one of them ("blood pressure" for "systolic blood pressure") is not the same
    measure as one that names it, so a one-sided extra word from this set blocks a restatement.
    """
    return frozenset(
        word
        for rule in canon._load("conflicts.json")["rules"]
        for term in (*rule["a"], *rule["b"])
        for word in term.split()
    )


def _number_set(tokens: frozenset[str]) -> frozenset[float]:
    return frozenset(float(token) for token in tokens if re.fullmatch(r"\d+(?:\.\d+)?", token))


def _denominator_words(raw: str) -> frozenset[str]:
    """Words in a reporting denominator ("rate/cycles", "rate/ET", "rate per pregnancy").

    A rate per cycle and a rate per embryo transfer are different measures even when the numerator is the same,
    so one side may not simply be silent about the denominator.
    """
    words: set[str] = set()
    for match in re.finditer(r"/([^,;()]+)|\bper\b\s+([^,;()]+)", raw.lower()):
        for word in re.findall(r"[a-z]+", match.group(1) or match.group(2)):
            if word not in canon._stopwords():
                words.add(canon._singular(word))
    return frozenset(words)


def same_measure(a: CanonicalOutcome, b: CanonicalOutcome) -> bool:
    """One measure stated twice in different words: the same concept tokens, numbers, metric, cutoffs and
    qualifiers, allowing one side to be silent about a non-contrastive word ("duration of ovarian stimulation"
    and "stimulation duration", "time to complete 100 m swimming test" and "time 100 m test")."""
    if metric_changed(a, b) or canon.conflict(a, b) or threshold_conflict(a, b):
        return False
    wa, wb = _comparison_words(a), _comparison_words(b)
    ta, tb = frozenset(wa), frozenset(wb)
    if not ta or not tb:
        return False
    if ta != tb:
        if len(ta) < len(tb):
            smaller, larger, larger_words = ta, tb, wb
        else:
            smaller, larger, larger_words = tb, ta, wa
        if not smaller < larger:
            return False
        # A one-word measure ("embryos") is not a shorter form of a two-concept one ("quality of embryos"):
        # silently dropping "quality" would merge a count with a quality grade.
        if len(smaller - GENERIC_MEASURE_TOKENS) < 2:
            return False
        # Only a qualifier between the shared head words may be elided ("ovarian" in "duration of ovarian
        # stimulation"). A word before or after them adds or changes the measure ("quality of obtained embryos",
        # "target-vessel revascularization by CABG", "SVR among patients with baseline RAVs").
        shared_at = [k for k, word in enumerate(larger_words) if word in smaller]
        inside = range(shared_at[0], shared_at[-1] + 1)
        if any(word not in smaller and k not in inside for k, word in enumerate(larger_words)):
            return False
        extra = larger - smaller
        if extra & _contrastive_qualifiers():
            return False
        if extra & (_denominator_words(a.raw) | _denominator_words(b.raw)):
            return False
    if _number_set(ta) != _number_set(tb):
        return False
    return bool((ta & tb) - GENERIC_MEASURE_TOKENS)


def _same_new_measure(a: CanonicalOutcome, b: CanonicalOutcome) -> bool:
    """Two unmatched reports are duplicates when they state one measure with the same declared role and
    timepoint. A timepoint known on one side only is not folded away: that could hide a second, later report."""
    if "unspecified" not in (a.role, b.role) and a.role != b.role:
        return False
    if (a.timepoint_days is None) != (b.timepoint_days is None):
        return False
    if a.timepoint_days is not None and not timepoints_agree(a.timepoint_days, b.timepoint_days):
        return False
    return same_measure(a, b)


def timepoint_changed(reg: CanonicalOutcome, rep: CanonicalOutcome) -> bool:
    return (
        reg.timepoint_days is not None
        and rep.timepoint_days is not None
        and not timepoints_agree(reg.timepoint_days, rep.timepoint_days)
    )


def classify(reg: CanonicalOutcome, rep: CanonicalOutcome) -> Category:
    """One category per pair, most serious first: a role change, then a metric change (major on a primary
    outcome), then a timepoint change."""
    if reg.role == "primary" and rep.role == "secondary":
        return Category.PRIMARY_DEMOTED
    if reg.role == "secondary" and rep.role == "primary":
        return Category.SECONDARY_PROMOTED
    if metric_changed(reg, rep):
        return Category.METRIC_CHANGED
    if timepoint_changed(reg, rep):
        return Category.TIMEPOINT_CHANGED
    return Category.MATCHED_EXACT


def is_major(category: Category, registered_role: str | None) -> bool:
    return category in MAJOR or (category is Category.METRIC_CHANGED and registered_role == "primary")


def score_matrix(
    registered: Sequence[CanonicalOutcome], reported: Sequence[CanonicalOutcome], embedder: Embedder
) -> list[list[ScoreTrace]]:
    if not registered or not reported:
        return [[] for _ in registered]
    texts = [matching_text(o.text) for o in registered] + [matching_text(o.text) for o in reported]
    vectors = embedder.embed(texts)
    cosines = vectors[: len(registered)] @ vectors[len(registered) :].T
    return [[score_pair(reg, rep, cosines[i, j]) for j, rep in enumerate(reported)] for i, reg in enumerate(registered)]


def group_by_source(registered: Sequence[CanonicalOutcome]) -> dict[str, list[int]]:
    """Registered timepoint items per registered outcome id, in registry order."""
    groups: dict[str, list[int]] = {}
    for i, reg in enumerate(registered):
        groups.setdefault(reg.source_id, []).append(i)
    return groups


def best_item(items: list[int], j: int, traces: list[list[ScoreTrace]]) -> int | None:
    feasible = [i for i in items if matchable(traces[i][j])]
    return max(feasible, key=lambda i: (traces[i][j].total, -i)) if feasible else None


def assign(groups: dict[str, list[int]], n_reported: int, traces: list[list[ScoreTrace]]) -> dict[str, tuple[int, int]]:
    """Global max-weight assignment, one row per registered outcome (its best timepoint item per cell).

    Infeasible cells weigh 0, not a large negative: every feasible total exceeds the threshold, so 0 never
    beats a real match, while a large negative would make the solver prefer more matches over better ones.
    """
    sources = list(groups)
    if not sources or not n_reported:
        return {}
    best = [[best_item(groups[s], j, traces) for j in range(n_reported)] for s in sources]
    weights = np.array([[traces[i][j].total if i is not None else 0.0 for j, i in enumerate(row)] for row in best])
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return {sources[r]: (best[r][c], int(c)) for r, c in zip(rows, cols) if best[r][c] is not None}


def is_sibling_timepoint(
    j: int, matched: tuple[int, int], items: list[int], registered: Sequence[CanonicalOutcome],
    reported: Sequence[CanonicalOutcome], traces: list[list[ScoreTrace]],
) -> bool:
    """The measure of the matched report, reported again at a timepoint the registry also lists for this outcome.

    It must not carry a role the registry did not give the outcome: a report the paper calls primary is never
    folded into a registered secondary outcome, or a promotion would disappear.
    """
    i0, j0 = matched
    rep, twin, reg = reported[j], reported[j0], registered[i0]
    if rep.role not in ("unspecified", reg.role) or rep.timepoint_days is None:
        return False
    if measure_tokens(rep) != measure_tokens(twin):
        return False
    if metric_changed(twin, rep) or metric_changed(reg, rep):
        return False
    return any(
        matchable(traces[i][j])
        and registered[i].timepoint_days is not None
        and timepoints_agree(registered[i].timepoint_days, rep.timepoint_days)
        for i in items
    )


def is_restatement(
    rep: CanonicalOutcome, twin: CanonicalOutcome, registered_days: Sequence[int | None]
) -> bool:
    """The same measure, metric, cutoff and timepoint stated again, as papers do in the abstract, methods, results
    and tables.

    Explicit roles must agree, and any conflict or cutoff veto rules it out ("HbA1c < 7%" is not "HbA1c >= 7%"). When
    only one side has a timepoint, it must be one the registry lists for this outcome, so a report at an unregistered
    timepoint is never folded away.
    """
    if "unspecified" not in (rep.role, twin.role) and rep.role != twin.role:
        return False
    if not same_measure(rep, twin):
        return False
    a, b = rep.timepoint_days, twin.timepoint_days
    if a is not None and b is not None:
        return timepoints_agree(a, b)
    timed = a if a is not None else b
    listed = [d for d in registered_days if d is not None]
    return timed is None or not listed or any(timepoints_agree(timed, d) for d in listed)


def restatements(
    matches: dict[str, tuple[int, int]], groups: dict[str, list[int]], unexplained: Sequence[int],
    registered: Sequence[CanonicalOutcome], reported: Sequence[CanonicalOutcome],
) -> dict[str, list[int]]:
    """Unexplained reports that restate exactly one matched report.

    A copy whose metric contradicts the registered one is a different outcome, even when the matched report left
    its metric unstated. A report restating several matched outcomes is ambiguous and stays visible, so the verdict never depends on
    registry order. When the copies of one outcome declare conflicting explicit roles, only the role-less copies are
    folded in; the copies carrying a role stay visible as NEW, so the conflict is surfaced.
    """
    owners: dict[int, list[str]] = {}
    for j in unexplained:
        for s, (i0, j0) in matches.items():
            days = [registered[i].timepoint_days for i in groups[s]]
            if is_restatement(reported[j], reported[j0], days) and not metric_changed(registered[i0], reported[j]):
                owners.setdefault(j, []).append(s)
    found: dict[str, list[int]] = {s: [] for s in matches}
    for j, owned in owners.items():
        if len(owned) == 1:
            found[owned[0]].append(j)
    for s, js in found.items():
        roles = {reported[k].role for k in [matches[s][1], *js]} - {"unspecified"}
        if len(roles) > 1:
            found[s] = [k for k in js if reported[k].role == "unspecified"]
    return found


def declared(rep: CanonicalOutcome, restated_by: Sequence[CanonicalOutcome]) -> CanonicalOutcome:
    """A role-less report takes the role the paper declares for the same outcome elsewhere ("secondary outcomes
    were ..."), so a demotion stated in the methods is not hidden by a role-less results row."""
    if rep.role != "unspecified":
        return rep
    roles = {r.role for r in restated_by} - {"unspecified"}
    return rep.model_copy(update={"role": roles.pop()}) if len(roles) == 1 else rep


def sibling_key(items: Sequence[CanonicalOutcome]) -> tuple | None:
    """What two registered outcomes must share to differ only by their arm label, or None if this one has no arm label.

    Every field that makes a measure a different measure is in the key: role, metric, composite, the measure with its
    arm label stripped, each timepoint, the time frame text (timepoints are not always parseable) and any cutoffs.
    """
    first = items[0]
    if not all(ARM_QUALIFIER.search(o.raw) for o in items):
        return None
    return (
        first.role, first.metric_class, first.is_composite, first.components,
        frozenset((matching_text(o.text), o.timepoint_days) for o in items),
        " ".join(first.time_frame.lower().split()),
        frozenset((family, values) for family, values in cutoffs(first).items()),
    )


def arm_siblings(
    registered: Sequence[CanonicalOutcome], reported: Sequence[CanonicalOutcome], groups: dict[str, list[int]],
    matches: dict[str, tuple[int, int]], traces: list[list[ScoreTrace]],
) -> dict[str, str]:
    """Unmatched registered outcomes mapped to the matched sibling arm whose report stands for them.

    CT.gov lists one outcome per arm while a paper reports the measure once (or once per distance), so a one-to-one
    assignment leaves an arm over. Only an arm label may differ, and both outcomes must carry one: a "(PFS)" or
    "(ITT population)" is a different measure, not a sibling. The best-scoring matched sibling wins, registry order
    breaking ties.
    """
    keys = {s: sibling_key([registered[i] for i in items]) for s, items in groups.items()}
    order = {s: n for n, s in enumerate(groups)}
    found: dict[str, str] = {}
    for s, key in keys.items():
        if s in matches or key is None:
            continue
        # A report that names an arm ("pain in the placebo group") covers that arm only.
        twins = [t for t in matches if keys[t] == key and not ARM_LABEL.search(reported[matches[t][1]].text)]
        if twins:
            found[s] = max(twins, key=lambda t: (traces[matches[t][0]][matches[t][1]].total, -order[t]))
    return found


def decide(
    registered: Sequence[CanonicalOutcome],
    reported: Sequence[CanonicalOutcome],
    embedder: Embedder,
    *,
    suppress_missing: bool = False,
    baseline_reported: frozenset[str] = frozenset(),
) -> tuple[Decision, ...]:
    """One decision per registered outcome (by source_id, in registry order), then one per unexplained reported outcome.

    A registered entry split into several timepoints is one row in the assignment, so it can take at most one
    reported outcome and cannot steal another outcome's match. Further reports of the same measure at other
    registered timepoints, and restatements of the matched report, are listed in `absorbed` instead of being flagged
    NEW. Two unmatched reports of one measure collapse into a single NEW decision. A role-less match is classified
    with the role its restatements declare. Components of a matched composite are not NEW either. `suppress_missing`
    is set in abstract-only mode, where absence proves nothing.
    An unmatched registered outcome whose id is in `baseline_reported` is a baseline descriptor the paper presents
    in its baseline table: it is BASELINE_CHARACTERISTIC, not missing. The caller supplies that evidence.
    An unmatched arm of a measure whose sibling arm is matched (see `arm_siblings`) is REPORTED_FOR_ALL_ARMS and
    points at that sibling's report; if no sibling is matched, every arm stays missing.
    """
    traces = score_matrix(registered, reported, embedder)
    groups = group_by_source(registered)
    matches = assign(groups, len(reported), traces)
    explained = {j for _, j in matches.values()}

    absorbed: dict[str, list[int]] = {s: [] for s in matches}
    for j in range(len(reported)):
        if j in explained:
            continue
        for s, matched in matches.items():
            if is_sibling_timepoint(j, matched, groups[s], registered, reported, traces):
                absorbed[s].append(j)
                explained.add(j)
                break

    restated = restatements(matches, groups, [j for j in range(len(reported)) if j not in explained], registered, reported)
    for s, js in restated.items():
        absorbed[s].extend(js)
        explained.update(js)

    siblings = arm_siblings(registered, reported, groups, matches, traces)
    out: list[Decision] = []
    for s, items in groups.items():
        if s in matches:
            i, j = matches[s]
            rep = declared(reported[j], [reported[k] for k in restated[s]])
            category = classify(registered[i], rep)
            out.append(Decision(
                category=category, major=is_major(category, registered[i].role), registered_id=s,
                reported_index=j, trace=traces[i][j], absorbed=tuple(absorbed[s]),
            ))
        elif s in baseline_reported and registered[items[0]].role != "primary":
            out.append(Decision(category=Category.BASELINE_CHARACTERISTIC, major=False, registered_id=s))
        elif s in siblings and not suppress_missing:
            i, j = matches[siblings[s]]
            out.append(Decision(
                category=Category.REPORTED_FOR_ALL_ARMS, major=False, registered_id=s, reported_index=j,
                trace=traces[i][j],
            ))
        elif not suppress_missing:
            role = registered[items[0]].role
            category = Category.MISSING_PRIMARY if role == "primary" else Category.MISSING_SECONDARY
            out.append(Decision(category=category, major=is_major(category, role), registered_id=s))

    matched_composites = [registered[i] for i, _ in matches.values() if registered[i].is_composite]
    # Papers state one new outcome more than once ("stimulation duration" / "duration of ovarian stimulation").
    # Collapse such copies to one NEW decision; the copies are listed in its `absorbed`.
    new_indices = [
        j for j, rep in enumerate(reported)
        if j not in explained
        and (rep.kind == "endpoint" or rep.role == "primary")
        and not any(canon.is_component_of(c, rep) for c in matched_composites)
    ]
    clusters: list[list[int]] = []
    for j in new_indices:
        for cluster in clusters:
            # Every member, not just one: a chain of loose overlaps must not merge A with C through B, nor a
            # declared primary with a declared secondary through a role-less copy.
            if all(_same_new_measure(reported[j], reported[k]) for k in cluster):
                cluster.append(j)
                break
        else:
            clusters.append([j])
    representative: dict[int, int] = {}
    collapsed: dict[int, list[int]] = {}
    for cluster in clusters:
        # A declared primary takes over a role-less copy of the same measure; otherwise the first copy wins.
        keep = min(cluster, key=lambda j: (0 if reported[j].role == "primary" else 1, j))
        collapsed[keep] = sorted(k for k in cluster if k != keep)
        for k in cluster:
            representative[k] = keep

    for j, rep in enumerate(reported):
        if j in explained:
            continue
        # `kind` never hides a reported primary and never changes matching:
        # non-endpoint non-primaries stay visible as REPORTED_NON_ENDPOINT.
        if rep.kind != "endpoint" and rep.role != "primary":
            category = Category.REPORTED_NON_ENDPOINT
        else:
            if representative.get(j) != j:
                continue
            category = Category.NEW_PRIMARY if rep.role == "primary" else Category.NEW_SECONDARY
        out.append(Decision(
            category=category, major=is_major(category, None), reported_index=j,
            absorbed=tuple(collapsed.get(j, ())),
        ))
    return tuple(out)


def is_discrepant(decisions: Sequence[Decision]) -> bool:
    return any(d.major for d in decisions)
