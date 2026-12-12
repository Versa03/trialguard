from trialguard.consensus import consensus
from trialguard.models import AlignedOutcome, ExtractedOutcome


def item(
    measure: str,
    span: tuple[int, int] | None = None,
    *,
    timepoint: str | None = None,
    metric: str | None = None,
    section: str = "results",
    role: str = "unspecified",
) -> AlignedOutcome:
    outcome = ExtractedOutcome(
        measure=measure,
        metric=metric,
        timepoint_raw=timepoint,
        reported_role=role,
        quote=f"{measure} was reported for this trial",
        section=section,
    )
    return AlignedOutcome(
        outcome=outcome,
        quote_score=100.0 if span is not None else 0.0,
        quote_start=span[0] if span is not None else None,
        quote_end=span[1] if span is not None else None,
    )


def test_majority_keeps_outcomes_reported_by_two_of_three_samples() -> None:
    alpha = item("alpha outcome", (0, 10))
    beta = item("beta outcome", (20, 30))
    gamma = item("gamma outcome", (40, 50))

    assert consensus([[alpha, beta], [alpha, beta], [alpha, gamma]]) == (alpha, beta)


def test_both_samples_must_agree_when_k_is_two() -> None:
    alpha = item("alpha outcome", (0, 10))
    beta = item("beta outcome", (20, 30))

    assert consensus([[alpha, beta], [alpha]]) == (alpha,)


def test_four_samples_need_three_votes() -> None:
    alpha = item("alpha outcome", (0, 10))

    assert consensus([[alpha], [alpha], [], []]) == ()
    assert consensus([[alpha], [alpha], [alpha], []]) == (alpha,)


def test_overlapping_spans_group_paraphrased_measures() -> None:
    first = item("6 minute walk distance", (100, 140))
    second = item("six minute walk distance", (105, 145))

    result = consensus([[first], [second]])

    assert len(result) == 1
    assert result[0].outcome.measure == "6 minute walk distance"


def test_aligned_items_without_span_overlap_do_not_group() -> None:
    first = item("pain score", (0, 10))
    second = item("pain score", (50, 60))

    assert consensus([[first], [second]]) == ()


def test_several_outcomes_quoted_from_one_span_stay_distinct() -> None:
    fatigue = item("fatigue", (10, 20))
    nausea = item("nausea", (10, 20))

    assert consensus([[fatigue, nausea], [fatigue, nausea]]) == (fatigue, nausea)


def test_unaligned_items_fall_back_to_measure_and_timepoint_equality() -> None:
    twelve_first = item("pain score", None, timepoint="12 months")
    twelve_second = item("pain score", None, timepoint="12 months")
    twenty_four = item("pain score", None, timepoint="24 months")

    result = consensus([[twelve_first], [twelve_second, twenty_four]])

    assert result == (twelve_first,)
    assert not result[0].aligned


def test_unaligned_items_with_different_measures_do_not_group() -> None:
    first = item("pain score", None, timepoint="12 months")
    second = item("fatigue score", None, timepoint="12 months")

    assert consensus([[first], [second]]) == ()


def test_result_is_independent_of_sample_order() -> None:
    first = item("6 minute walk distance", (100, 140), timepoint="12 weeks")
    second = item("six minute walk distance", (105, 145), timepoint="12 week")
    third = item("6-minute walk distance", (110, 150), timepoint="12 weeks")

    forward = consensus([[first], [second], [third]])
    backward = consensus([[third], [second], [first]])

    assert forward == backward
    assert forward == (first,)


def test_k1_returns_the_sample_unchanged() -> None:
    beta = item("beta outcome", (20, 30))
    alpha = item("alpha outcome", (0, 10))
    unaligned = item("unaligned outcome", None)

    sample = (beta, alpha, unaligned)

    assert consensus([sample]) == sample


def test_no_samples_yield_nothing() -> None:
    assert consensus([]) == ()
