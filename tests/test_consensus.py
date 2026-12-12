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


def test_cross_section_identical_measure_groups_without_span_overlap() -> None:
    methods = item("sustained virologic response", (0, 30), timepoint="12 weeks", section="methods")
    results = item("sustained virologic response", (500, 530), timepoint="week 12", section="results")

    assert consensus([[methods], [results]]) == (methods,)


def test_cross_section_paraphrase_needs_high_token_overlap() -> None:
    first = item("pain score at rest", (0, 20))
    second = item("fatigue score at rest", (500, 520))

    assert consensus([[first], [second]]) == ()


def test_identical_span_paraphrase_groups_on_canonical_token_overlap() -> None:
    first = item("HCV RNA <15 IU/ml at week 2", (10, 40), timepoint="week 2")
    second = item("HCV RNA <15 IU/ml during treatment", (10, 40), timepoint="week 2")

    assert consensus([[first], [second]]) == (first,)


def test_timepoint_wording_does_not_split_identical_measures() -> None:
    first = item("pain score", (10, 40), timepoint="12 weeks")
    second = item("pain score", (10, 40), timepoint="week 12")

    assert consensus([[first], [second]]) == (first,)


def test_timepoints_outside_ten_percent_stay_distinct() -> None:
    first = item("pain score", (10, 40), timepoint="12 weeks")
    second = item("pain score", (10, 40), timepoint="24 weeks")

    assert consensus([[first], [second]]) == ()


def test_conflicting_thresholds_stay_distinct_on_one_span() -> None:
    grade_three = item("adverse event grade 3", (10, 40))
    grade_four = item("adverse event grade 4", (10, 40))

    assert consensus([[grade_three], [grade_four]]) == ()


def test_five_adverse_events_quoted_from_one_table_row_stay_distinct() -> None:
    events = [
        item("headache", (100, 150)),
        item("fatigue", (100, 150)),
        item("nausea", (100, 150)),
        item("back pain", (100, 150)),
        item("chest pain", (100, 150)),
    ]

    result = consensus([events, events])

    assert len(result) == 5
    assert {o.outcome.measure for o in result} == {o.outcome.measure for o in events}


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


def test_two_items_from_one_sample_never_merge_through_a_third() -> None:
    first = item("six minute walk distance", (0, 20))
    sibling = item("six minute walk distance", (30, 50))
    shared = item("six minute walk distance", (0, 25))

    assert consensus([[first, sibling], [shared]]) == (first,)


def test_result_is_independent_of_every_sample_permutation() -> None:
    from itertools import permutations

    first = [item("pain score", (10, 40), timepoint="12 weeks"), item("fatigue", (10, 40))]
    second = [item("pain score", (500, 530), timepoint="week 12"), item("nausea", (10, 40))]
    third = [item("pain score", (10, 40), timepoint="12 weeks")]

    samples = [first, second, third]
    expected = consensus(samples)

    for order in permutations(range(3)):
        assert consensus([samples[index] for index in order]) == expected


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


def _kind_item(kind: str):
    from trialguard.models import AlignedOutcome, ExtractedOutcome

    outcome = ExtractedOutcome(
        measure="Overall survival", metric=None, timepoint_raw=None, reported_role="secondary",
        quote="Overall survival was longer.", section="results", kind=kind,
    )
    return AlignedOutcome(outcome=outcome, quote_score=100.0, quote_start=10, quote_end=38)


def test_representative_kind_does_not_depend_on_sample_order():
    from itertools import permutations

    from trialguard.consensus import consensus

    samples = [[_kind_item("endpoint")], [_kind_item("safety_event")], [_kind_item("safety_event")]]
    kinds = {consensus(list(order))[0].outcome.kind for order in permutations(samples)}
    assert len(kinds) == 1


def _measure_item(measure: str, start: int):
    from trialguard.models import AlignedOutcome, ExtractedOutcome

    outcome = ExtractedOutcome(
        measure=measure, metric=None, timepoint_raw=None, reported_role="secondary",
        quote=measure, section="results",
    )
    return AlignedOutcome(outcome=outcome, quote_score=100.0, quote_start=start, quote_end=start + len(measure))


def test_opposite_cutoffs_are_not_grouped():
    from trialguard.consensus import consensus

    hi = "Overall survival by PD-L1 expression >=1%"
    lo = "Overall survival by PD-L1 expression <1%"
    merged = consensus([[_measure_item(hi, 0), _measure_item(lo, 60)], [_measure_item(hi, 0), _measure_item(lo, 60)]])
    assert sorted(o.outcome.measure for o in merged) == sorted([hi, lo])
    split = consensus([[_measure_item(hi, 0)], [_measure_item(lo, 0)]])
    assert len(split) == 0


def test_day_count_and_week_timepoint_restatements_group():
    from trialguard.consensus import consensus

    a = _measure_item("28-day all-cause mortality", 0)
    b = _measure_item("all-cause mortality at 4 weeks", 0)
    assert len(consensus([[a], [b]])) == 1
