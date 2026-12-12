"""Benchmark metrics (FR-10). Pure functions over plain mappings; no model or network imports."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

CATEGORIES: tuple[str, ...] = (
    "MATCHED_EXACT",
    "PRIMARY_DEMOTED",
    "SECONDARY_PROMOTED",
    "TIMEPOINT_CHANGED",
    "METRIC_CHANGED",
    "MISSING_PRIMARY",
    "MISSING_SECONDARY",
    "NEW_PRIMARY",
    "NEW_SECONDARY",
)

# COMPare only records whether an outcome was reported at all, so its gold rows use
# the coarse REPORTED label instead of the fine registered-outcome categories.
REPORTED = "REPORTED"
FINE_CATEGORIES: tuple[str, ...] = CATEGORIES

# A gold row labels one registered outcome, so it can only ever hold one of these.
REGISTERED_CATEGORIES: tuple[str, ...] = CATEGORIES[:7] + (REPORTED,)

# BASELINE_CHARACTERISTIC is a prediction-only verdict: a registered baseline
# descriptor the paper reports in its baseline table rather than as an endpoint.
# Gold labels cannot express it, and it is deliberately absent from CATEGORIES so
# count_mae never treats it as a discrepancy.
OUTCOME_CATEGORIES: tuple[str, ...] = REGISTERED_CATEGORIES + ("BASELINE_CHARACTERISTIC",)


@dataclass(frozen=True)
class CategoryScore:
    precision: float
    recall: float
    f1: float
    support: int
    predicted: int


@dataclass(frozen=True)
class OutcomeReport:
    per_category: dict[str, CategoryScore]
    macro_f1: float
    n: int


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def outcome_metrics(
    gold: Mapping[str, str],
    pred: Mapping[str, str],
    categories: Sequence[str] = OUTCOME_CATEGORIES,
) -> OutcomeReport:
    """Per-category precision/recall/F1 over registered outcomes, plus macro-F1.

    `gold` and `pred` are keyed by a unique registered-outcome key (the runner uses
    ``<nct_id>:<registered_id>``). A gold key with no prediction counts as a recall miss.
    Categories absent from both gold and predictions are excluded from the macro average.
    Unknown categories raise rather than silently shrinking the label set.
    """
    if not gold:
        raise ValueError("outcome_metrics requires at least one gold outcome")
    support = dict.fromkeys(categories, 0)
    predicted = dict.fromkeys(categories, 0)
    true_positive = dict.fromkeys(categories, 0)

    for key, gold_category in gold.items():
        if gold_category not in support:
            raise ValueError(
                f"gold outcome {key!r} has unknown category {gold_category!r}; "
                f"expected one of {list(categories)}"
            )
        support[gold_category] += 1
        pred_category = pred.get(key)
        if pred_category is None:
            continue
        if pred_category not in predicted:
            raise ValueError(
                f"predicted outcome {key!r} has unknown category {pred_category!r}; "
                f"expected one of {list(categories)}"
            )
        predicted[pred_category] += 1
        if pred_category == gold_category:
            true_positive[gold_category] += 1

    per_category: dict[str, CategoryScore] = {}
    for category in categories:
        if support[category] == 0 and predicted[category] == 0:
            continue
        precision = _ratio(true_positive[category], predicted[category])
        recall = _ratio(true_positive[category], support[category])
        per_category[category] = CategoryScore(
            precision=precision,
            recall=recall,
            f1=_f1(precision, recall),
            support=support[category],
            predicted=predicted[category],
        )

    macro_f1 = sum(score.f1 for score in per_category.values()) / len(per_category)
    return OutcomeReport(per_category=per_category, macro_f1=macro_f1, n=len(gold))


def category_counts(categories: Iterable[str]) -> dict[str, int]:
    counts = dict.fromkeys(CATEGORIES, 0)
    for category in categories:
        if category in counts:
            counts[category] += 1
    return counts


def count_mae(
    gold_by_trial: Mapping[str, Mapping[str, int]],
    pred_by_trial: Mapping[str, Mapping[str, int]],
    categories: Sequence[str] = FINE_CATEGORIES,
) -> float:
    """Mean absolute count error per trial and category (missing counts are zero).

    An empty trial set or an empty category list is refused: ``0.0`` would read as a
    perfect score when nothing was measured.
    """
    if not gold_by_trial:
        raise ValueError("count_mae requires at least one trial")
    category_list = tuple(categories)
    if not category_list:
        raise ValueError("count_mae requires at least one category")
    total = 0
    for trial, gold_counts in gold_by_trial.items():
        pred_counts = pred_by_trial.get(trial, {})
        for category in category_list:
            total += abs(pred_counts.get(category, 0) - gold_counts.get(category, 0))
    return total / (len(gold_by_trial) * len(category_list))


def confusion(
    gold: Mapping[str, bool], pred: Mapping[str, bool]
) -> tuple[int, int, int, int]:
    """Return (true_negative, false_positive, false_negative, true_positive)."""
    tn = fp = fn = tp = 0
    for key, gold_value in gold.items():
        predicted = bool(pred.get(key, False))
        actual = bool(gold_value)
        if actual and predicted:
            tp += 1
        elif actual and not predicted:
            fn += 1
        elif not actual and predicted:
            fp += 1
        else:
            tn += 1
    return tn, fp, fn, tp


def balanced_accuracy(gold: Mapping[str, bool], pred: Mapping[str, bool]) -> float | None:
    """Mean of sensitivity and specificity; ``None`` when gold holds a single class.

    A single-class gold set (the common COMPare case at 87 % base rate) has no
    specificity to measure, so ``0.0`` would falsely make a perfect predictor look worst.
    """
    tn, fp, fn, tp = confusion(gold, pred)
    if (tp + fn) == 0 or (tn + fp) == 0:
        return None
    return ((tp / (tp + fn)) + (tn / (tn + fp))) / 2


def mcc(gold: Mapping[str, bool], pred: Mapping[str, bool]) -> float | None:
    """Matthews correlation coefficient; ``None`` when gold holds a single class.

    A constant predictor on a two-class gold set has a vanishing MCC denominator and
    scores ``0.0`` (the base-rate trap the benchmark must expose).
    """
    tn, fp, fn, tp = confusion(gold, pred)
    if (tp + fn) == 0 or (tn + fp) == 0:
        return None
    denominator = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return _ratio(tp * tn - fp * fn, denominator)


def _fraction_stable(runs: Sequence[Mapping[str, object]]) -> float:
    if not runs:
        raise ValueError("stability requires at least one run")
    keys = set().union(*runs)
    if not keys:
        raise ValueError("stability is undefined when every run is empty")
    stable = sum(1 for key in keys if len({run.get(key) for run in runs}) == 1)
    return stable / len(keys)


def stability(runs: Sequence[Mapping[str, str]]) -> float:
    """Fraction of decision keys with an identical value across every run."""
    return _fraction_stable(runs)


def trial_stability(runs: Sequence[Mapping[str, str]]) -> float:
    """Fraction of trials whose discrepant verdict is identical across every run."""
    return _fraction_stable(runs)


def cost_metrics(usages: Iterable[object]) -> dict[str, float]:
    """Mean USD and token counts per paper from objects exposing `.usd`/`.*_tokens`."""
    rows = list(usages)
    if not rows:
        raise ValueError("cost_metrics requires at least one usage record")
    n = len(rows)
    input_tokens = sum(getattr(row, "input_tokens", 0) for row in rows)
    output_tokens = sum(getattr(row, "output_tokens", 0) for row in rows)
    return {
        "mean_usd": sum(getattr(row, "usd", 0.0) for row in rows) / n,
        "mean_input_tokens": input_tokens / n,
        "mean_output_tokens": output_tokens / n,
        "mean_tokens": (input_tokens + output_tokens) / n,
    }


def alignment_rate(aligned: Iterable[bool]) -> float | None:
    """Fraction of reported outcomes whose quote aligned; ``None`` when there are none."""
    flags = list(aligned)
    return sum(1 for flag in flags if flag) / len(flags) if flags else None
