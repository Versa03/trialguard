"""FR-6 deterministic verdict engine: pooled Hungarian matching of registered vs reported outcomes.

No LLM and no network. Given the same canonical outcomes and embeddings, the output is byte-identical.
"""

from __future__ import annotations

import re
from collections.abc import Container, Sequence
from typing import Protocol

import numpy as np
from scipy.optimize import linear_sum_assignment

from trialguard import canon
from trialguard.models import CanonicalOutcome, Category, Decision, MetricClass, Paper, RegisteredOutcome, ScoreTrace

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


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


def matching_text(text: str) -> str:
    """The measure itself: framing and timepoint phrases removed, the original kept if nothing is left."""
    words = TIMEPOINT.sub(" ", FRAMING.sub(" ", text)).split()
    while words and words[0] in CONNECTIVES:
        words.pop(0)
    while words and words[-1] in CONNECTIVES:
        words.pop()
    return " ".join(words) or text


def measure_tokens(o: CanonicalOutcome) -> frozenset[str]:
    """Tokens naming what was measured: no framing and no timepoint phrase, numbers that are part of it kept."""
    return canon._tokens(matching_text(o.text)) - FRAMING_TOKENS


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
    if measure_tokens(rep) != measure_tokens(twin) or metric_changed(twin, rep):
        return False
    if canon.conflict(twin, rep) or threshold_conflict(twin, rep):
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


def decide(
    registered: Sequence[CanonicalOutcome],
    reported: Sequence[CanonicalOutcome],
    embedder: Embedder,
    *,
    suppress_missing: bool = False,
    baseline_ids: Container[str] = (),
) -> tuple[Decision, ...]:
    """One decision per registered outcome (by source_id, in registry order), then one per unexplained reported outcome.

    A registered entry split into several timepoints is one row in the assignment, so it can take at most one
    reported outcome and cannot steal another outcome's match. Further reports of the same measure at other
    registered timepoints, and restatements of the matched report, are listed in `absorbed` instead of being flagged
    NEW. A role-less match is classified with the role its restatements declare. Components of a matched composite
    are not NEW either. `suppress_missing` is set in abstract-only mode, where absence proves nothing.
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
        elif not suppress_missing:
            role = registered[items[0]].role
            if s in baseline_ids:
                category = Category.BASELINE_CHARACTERISTIC
            else:
                category = Category.MISSING_PRIMARY if role == "primary" else Category.MISSING_SECONDARY
            out.append(Decision(category=category, major=is_major(category, role), registered_id=s))

    matched_composites = [registered[i] for i, _ in matches.values() if registered[i].is_composite]
    for j, rep in enumerate(reported):
        if j in explained:
            continue
        # `kind` never hides a reported primary and never changes matching:
        # non-endpoint non-primaries stay visible as REPORTED_NON_ENDPOINT.
        if rep.kind != "endpoint" and rep.role != "primary":
            category = Category.REPORTED_NON_ENDPOINT
        else:
            if any(canon.is_component_of(c, rep) for c in matched_composites):
                continue
            category = Category.NEW_PRIMARY if rep.role == "primary" else Category.NEW_SECONDARY
        out.append(Decision(category=category, major=is_major(category, None), reported_index=j))
    return tuple(out)


def is_discrepant(decisions: Sequence[Decision]) -> bool:
    return any(d.major for d in decisions)


# --- baseline characteristics -------------------------------------------------
#
# Registries often file baseline descriptors (age, sex, weight, personal bests) as
# secondary "outcomes". The paper reports them in its baseline-characteristics
# table, not as endpoints, so extraction never yields them and they would be flagged
# MISSING_*. When the measure names a baseline descriptor and the paper text the
# pipeline already holds reports it in a baseline context, the honest verdict is
# BASELINE_CHARACTERISTIC rather than a missing outcome.

# A change/gain/loss cue means the measure is an endpoint delta, not a descriptor.
_CHANGE_CUE = re.compile(
    r"\b(?:change|changes|changed|difference|differences|reduction|reductions|reduce|reduces|"
    r"increase|increases|increased|increasing|decrease|decreases|decreased|decreasing|"
    r"improvement|improvements|improve|improves|improved|loss|losses|gain|gains|delta)\w*\b"
)

# Measure vocabulary for demographics / anthropometrics / performance baselines.
_BASELINE_MEASURE = re.compile(
    r"\b(?:age|sex|gender|race|ethnicity|height|weight|body mass index|bmi|"
    r"waist(?:\s+circumference)?|hip\s+circumference|head\s+circumference|arm\s+span|"
    r"body\s+fat|skinfold|classification|comorbidit\w*|smoking\s+status|tobacco\s+use|"
    r"personal\s+(?:best|mark|record)|best\s+time\s+record|time\s+record|"
    r"(?:daily|weekly|average|mean)\s+training\s+(?:time|volume|hours?|frequency|load|sessions?)|"
    r"(?:best|preferred|dominant|favorite|favoured|primary)\s+(?:swimming\s+)?stroke|"
    r"stroke\s+(?:type|style|technique)|sporting\s+level|performance\s+level|"
    r"years?\s+of\s+experience|baseline\s+\w+)\b"
)

# Time frames that only ever describe the pre-randomisation state.
_BASELINE_TIMEFRAME = re.compile(
    r"(?i)\b(?:baseline|day\s*0|at\s+(?:enrol+ment|randomi[sz]ation|study\s+(?:entry|inclusion|start))|"
    r"prior\s+to\s+(?:enrol+ment|randomi[sz]ation|intervention|treatment)|"
    r"before\s+(?:randomi[sz]ation|intervention|treatment|enrol+ment|study))\b"
)

# Phrases that mark sections/tables reporting baseline or eligibility data.
_BASELINE_CUE = re.compile(
    r"(?i)\b(?:baseline\s+(?:characteristics?|demographics?|data|measurements?|values?|scores?|"
    r"assessments?|tables?|groups?|visits?|periods?|examinations?)|demographics?|"
    r"anthropometrics?|socio-?demographics?|"
    r"(?:participant|patient|subject|enrol+ment|eligibility)\s+characteristics?|"
    r"inclusion\s+criteria|eligibility\s+criteria|personal\s+(?:best|record)s?)\b"
)

_TABLE_REF = re.compile(r"[Tt]able\s*(\d+)")
_TABLE_LABEL = re.compile(r"\s*Table\s*(\d+)")


def _registered_source(reg: RegisteredOutcome) -> str:
    """Same measure-or-description choice canonicalize_registered makes."""
    measure = reg.measure.strip()
    description = reg.description.strip()
    if description and canon._is_generic_measure(measure):
        return description
    return measure or description


def is_baseline_descriptor(reg: RegisteredOutcome) -> bool:
    """True when the registered outcome names a baseline characteristic rather than an endpoint.

    Judged from the measure/description text and the time frame only: demographics,
    anthropometrics and performance-at-entry measures qualify, as does any measure whose
    time frame is baseline-only ("baseline", "day 0", "at enrollment") with no later
    timepoints. A change/gain/loss cue disqualifies the measure: "change in weight" is
    an endpoint delta even though it contains "weight".
    """
    text = canon._canonical_text(_registered_source(reg))
    if _CHANGE_CUE.search(text):
        return False
    if _BASELINE_MEASURE.search(text):
        return True
    timeframe = reg.time_frame or ""
    return bool(_BASELINE_TIMEFRAME.search(timeframe)) and not canon.timepoint_days(timeframe)


def _evidence_terms(text: str) -> tuple[str, ...]:
    """Paper-side terms that report this descriptor when its own tokens never appear.

    Sex is usually reported as men/women, a swimming stroke as style or stroke names,
    and personal marks as "personal best". Without these, a descriptor whose measure
    wording differs from the paper's would be wrongly kept MISSING.
    """
    terms: list[str] = []
    if re.search(r"\b(?:sex|gender)\b", text):
        terms += ["sex", "gender", "male", "female", "man", "men", "woman", "women"]
    if re.search(
        r"\b(?:best|preferred|dominant|favorite|favoured|primary)\s+(?:swimming\s+)?stroke\b"
        r"|\bstroke\s+(?:type|style|technique)\b",
        text,
    ):
        terms += ["stroke", "style", "breaststroke", "backstroke", "butterfly", "crawl", "freestyle"]
    if re.search(r"\bpersonal\s+(?:best|mark|record)\b|\bbest\s+time\s+record\b|\btime\s+record\b", text):
        terms += ["personal best", "personal mark", "personal record", "best time record", "time record"]
    if re.search(r"\b(?:daily|weekly|average|mean)\s+training\s+(?:time|volume|hours?|frequency|load|sessions?)\b", text):
        terms += ["training", "training time", "hour"]
    return tuple(terms)


def _evidence_term_present(term: str, canon_corpus: str, corpus_tokens: frozenset[str]) -> bool:
    if " " not in term:
        return term in corpus_tokens
    return re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", canon_corpus) is not None


def _baseline_corpus(paper: Paper) -> str:
    """Paper text in a baseline/eligibility context: cued sections plus the tables they cite."""
    cued: list[str] = []
    refs: set[int] = set()
    for section in paper.sections:
        if section.name == "table" or not _BASELINE_CUE.search(section.text):
            continue
        cued.append(section.text)
        refs.update(int(n) for n in _TABLE_REF.findall(section.text))
    parts = list(cued)
    for section in paper.sections:
        if section.name != "table":
            continue
        label = _TABLE_LABEL.match(section.text)
        if (label and int(label.group(1)) in refs) or _BASELINE_CUE.search(section.text):
            parts.append(section.text)
    return "\n".join(parts)


def reported_as_baseline(paper: Paper, reg: RegisteredOutcome) -> bool:
    """True when the paper reports this registered descriptor in its baseline data.

    Evidence is deterministic: the descriptor's measure tokens must mostly appear in the
    baseline-context corpus, or one of its known reporting paraphrases (men/women for
    sex, style for stroke, personal best for personal marks) must appear there.
    """
    corpus = _baseline_corpus(paper)
    if not corpus.strip():
        return False
    canon_corpus = canon._canonical_text(corpus)
    corpus_tokens = canon._tokens(canon_corpus)
    text = canon._canonical_text(_registered_source(reg))
    measure_tokens = canon._tokens(text)
    if not measure_tokens:
        return False
    if len(measure_tokens & corpus_tokens) / len(measure_tokens) >= 0.5:
        return True
    return any(_evidence_term_present(t, canon_corpus, corpus_tokens) for t in _evidence_terms(text))


def baseline_reported_ids(outcomes: Sequence[RegisteredOutcome], paper: Paper) -> frozenset[str]:
    """Ids of registered outcomes that are baseline descriptors the paper does report."""
    return frozenset(o.id for o in outcomes if is_baseline_descriptor(o) and reported_as_baseline(paper, o))
