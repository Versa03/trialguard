from types import SimpleNamespace

import pytest

from trialguard.metrics import (
    alignment_rate,
    balanced_accuracy,
    confusion,
    cost_metrics,
    count_mae,
    mcc,
    outcome_metrics,
    stability,
    trial_stability,
)


def test_outcome_metrics_perfect() -> None:
    gold = {"a": "MATCHED_EXACT", "b": "MISSING_PRIMARY", "c": "MISSING_SECONDARY"}
    report = outcome_metrics(gold, dict(gold))
    assert report.n == 3
    assert report.macro_f1 == 1.0
    assert set(report.per_category) == {
        "MATCHED_EXACT",
        "MISSING_PRIMARY",
        "MISSING_SECONDARY",
    }
    assert all(score.f1 == 1.0 for score in report.per_category.values())


def test_outcome_metrics_all_wrong_is_zero() -> None:
    gold = {"a": "MATCHED_EXACT", "b": "MATCHED_EXACT"}
    pred = {"a": "MISSING_PRIMARY", "b": "MISSING_PRIMARY"}
    report = outcome_metrics(gold, pred)
    assert report.macro_f1 == 0.0
    assert report.per_category["MATCHED_EXACT"].recall == 0.0
    assert report.per_category["MISSING_PRIMARY"].precision == 0.0


def test_outcome_metrics_partial_and_missing_prediction() -> None:
    gold = {"a": "MATCHED_EXACT", "b": "MATCHED_EXACT", "c": "MISSING_SECONDARY"}
    pred = {"a": "MATCHED_EXACT", "b": "MISSING_SECONDARY", "c": "MISSING_SECONDARY"}
    report = outcome_metrics(gold, pred)
    matched = report.per_category["MATCHED_EXACT"]
    missing = report.per_category["MISSING_SECONDARY"]
    assert matched.precision == pytest.approx(1.0)
    assert matched.recall == pytest.approx(0.5)
    assert matched.f1 == pytest.approx(2 / 3)
    assert missing.precision == pytest.approx(0.5)
    assert missing.recall == pytest.approx(1.0)
    assert report.macro_f1 == pytest.approx(2 / 3)

    no_prediction = outcome_metrics({"a": "MATCHED_EXACT"}, {})
    assert no_prediction.per_category["MATCHED_EXACT"].recall == 0.0
    assert no_prediction.per_category["MATCHED_EXACT"].predicted == 0


def test_outcome_metrics_refuses_empty_and_unknown_categories() -> None:
    with pytest.raises(ValueError):
        outcome_metrics({}, {})
    # A typo used to be skipped while still counting in n.
    with pytest.raises(ValueError, match="unknown category"):
        outcome_metrics({"a": "MISSING_PRIM"}, {})
    # NEW_* are counts, never gold registered-outcome rows.
    with pytest.raises(ValueError, match="unknown category"):
        outcome_metrics({"a": "NEW_PRIMARY"}, {})
    with pytest.raises(ValueError, match="unknown category"):
        outcome_metrics({"a": "MATCHED_EXACT"}, {"a": "BOGUS"})


def test_count_mae_averages_over_trials_and_categories() -> None:
    gold = {"t": {"MATCHED_EXACT": 2}}
    pred = {"t": {"MATCHED_EXACT": 1, "MISSING_PRIMARY": 1}}
    assert count_mae(gold, pred) == pytest.approx(2 / 9)
    assert count_mae({"t": {"MATCHED_EXACT": 1}}, {"t": {"MATCHED_EXACT": 1}}) == 0.0


def test_count_mae_refuses_empty_trials_or_categories() -> None:
    with pytest.raises(ValueError):
        count_mae({}, {})
    with pytest.raises(ValueError):
        count_mae({"t": {}}, {"t": {}}, categories=())


def test_always_discrepant_has_high_accuracy_but_zero_mcc() -> None:
    gold = {f"t{i}": i < 87 for i in range(100)}
    pred = {key: True for key in gold}

    tn, fp, fn, tp = confusion(gold, pred)
    assert (tn, fp, fn, tp) == (0, 13, 0, 87)
    assert (tp + tn) / len(gold) == pytest.approx(0.87)
    assert balanced_accuracy(gold, pred) == pytest.approx(0.5)
    assert mcc(gold, pred) == 0.0


def test_single_class_gold_returns_none_not_misleading_zero() -> None:
    # A perfect predictor on an all-discrepant gold set must not score 0.0.
    all_discrepant = {f"t{i}": True for i in range(8)}
    assert balanced_accuracy(all_discrepant, dict(all_discrepant)) is None
    assert mcc(all_discrepant, dict(all_discrepant)) is None

    all_consistent = {f"t{i}": False for i in range(8)}
    assert balanced_accuracy(all_consistent, dict(all_consistent)) is None
    assert mcc(all_consistent, dict(all_consistent)) is None


def test_two_class_perfect_scores_one() -> None:
    gold = {"a": True, "b": False, "c": True, "d": False}
    assert balanced_accuracy(gold, dict(gold)) == 1.0
    assert mcc(gold, dict(gold)) == pytest.approx(1.0)


def test_stability_fraction_identical_across_runs() -> None:
    runs = [{"a": "X", "b": "Y"}, {"a": "X", "b": "Z"}, {"a": "X", "b": "Y"}]
    assert stability(runs) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        stability([])
    with pytest.raises(ValueError):
        stability([{}])


def test_trial_stability_detects_verdict_flip() -> None:
    stable = [{"t": "DISCREPANT"}, {"t": "DISCREPANT"}]
    assert trial_stability(stable) == 1.0
    flipped = [{"t": "CONSISTENT"}, {"t": "DISCREPANT"}]
    assert trial_stability(flipped) == 0.0


def test_cost_and_alignment_rates() -> None:
    usages = [
        SimpleNamespace(usd=0.01, input_tokens=100, output_tokens=50),
        SimpleNamespace(usd=0.03, input_tokens=300, output_tokens=150),
    ]
    cost = cost_metrics(usages)
    assert cost["mean_usd"] == pytest.approx(0.02)
    assert cost["mean_input_tokens"] == pytest.approx(200)
    assert cost["mean_output_tokens"] == pytest.approx(100)
    assert cost["mean_tokens"] == pytest.approx(300)
    with pytest.raises(ValueError):
        cost_metrics([])
    assert alignment_rate([True, False, True]) == pytest.approx(2 / 3)
    assert alignment_rate([]) is None
