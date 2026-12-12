import json
import os
from pathlib import Path

import numpy as np
import pytest

from trialguard import canon, pipeline, registry, verdict
from trialguard.models import AlignedOutcome, Category, ExtractedOutcome, Paper, RegisteredOutcome, ResolvedIds, Usage

needs_model = pytest.mark.skipif(not os.environ.get("TRIALGUARD_EMBED_TESTS"), reason="loads the ONNX model")


def registered(measure, role="primary", time_frame="", sid=None):
    sid = sid or ("P1" if role == "primary" else "S1")
    return list(canon.canonicalize_registered(RegisteredOutcome(id=sid, role=role, measure=measure, time_frame=time_frame)))


def reported(measure, index=0, role="unspecified", timepoint=None, metric=None, kind="endpoint"):
    outcome = ExtractedOutcome(
        measure=measure, reported_role=role, timepoint_raw=timepoint, metric=metric, quote="q", section="results", kind=kind,
    )
    return canon.canonicalize_reported(AlignedOutcome(outcome=outcome, quote_score=100), index)


@pytest.fixture(scope="module")
def embedder():
    from trialguard.embed import FastEmbedder

    return FastEmbedder()


def matches(embedder, a, b):
    return verdict.matchable(verdict.score_matrix(registered(a), [reported(b)], embedder)[0][0])


@needs_model
@pytest.mark.parametrize(
    "a, b",
    [
        ("change from baseline in pain score", "change from baseline in depression score"),
        ("mean change from baseline in HbA1c", "mean change from baseline in LDL cholesterol"),
        ("number of participants with headache", "number of participants with diarrhoea"),
        ("proportion of patients with stroke", "proportion of patients with nausea"),
        ("time to first stroke", "time to first hospitalisation"),
        ("mean change in body weight", "mean change in blood pressure"),
        ("systolic blood pressure", "diastolic blood pressure"),
    ],
)
def test_different_measures_with_shared_framing_do_not_match(embedder, a, b):
    assert not matches(embedder, a, b)


@needs_model
@pytest.mark.parametrize(
    "a, b",
    [
        ("Change in HbA1c", "glycated hemoglobin change from baseline"),
        ("All-cause mortality", "death from any cause"),
        ("Quality of life (EQ-5D)", "EQ-5D index score"),
        ("Major bleeding", "major haemorrhage"),
        ("Pain intensity (VAS)", "pain visual analogue scale score"),
    ],
)
def test_same_measure_in_different_words_matches(embedder, a, b):
    assert matches(embedder, a, b)


@needs_model
def test_real_pipeline_end_to_end_is_byte_identical(embedder):
    regs = registered("Change in HbA1c", time_frame="Baseline, 12 and 26 weeks") + registered("Systolic blood pressure", "secondary", "26 weeks")
    reps = [reported("glycated hemoglobin change from baseline", 0, "primary", "26 weeks"), reported("Diastolic blood pressure", 1, "secondary", "26 weeks")]
    runs = {"".join(d.model_dump_json() for d in verdict.decide(regs, reps, embedder)) for _ in range(5)}
    assert len(runs) == 1
    assert [(d.registered_id, d.category) for d in verdict.decide(regs, reps, embedder)] == [
        ("P1", Category.MATCHED_EXACT), ("S1", Category.MISSING_SECONDARY), (None, Category.NEW_SECONDARY),
    ]


class ExactTextEmbedder:
    def embed(self, texts):
        import numpy as np

        vocab = sorted(set(texts))
        return np.array([[1.0 if t == v else 0.0 for v in vocab] for t in texts])


def test_real_conflict_rules_veto_inside_decide():
    decisions = verdict.decide(registered("Systolic blood pressure"), [reported("Diastolic blood pressure", role="primary")], ExactTextEmbedder())
    assert {d.category for d in decisions} == {Category.MISSING_PRIMARY, Category.NEW_PRIMARY}


def categories(decisions):
    return [(d.registered_id, d.reported_index, d.category) for d in decisions]


@needs_model
@pytest.mark.parametrize("time_frame, t0, t1", [("at 3, 6 and 12 months", "12 months", "6 months"), ("52 weeks", "52 weeks", "52 weeks")])
def test_a_primary_report_is_never_absorbed_into_a_secondary_outcome(embedder, time_frame, t0, t1):
    regs = registered("mean change from baseline in HbA1c", "secondary", time_frame)
    reps = [reported("mean change from baseline in HbA1c", 0, "secondary", t0, "mean"),
            reported("mean change from baseline in HbA1c", 1, "primary", t1, "mean")]
    decisions = verdict.decide(regs, reps, embedder)
    assert verdict.is_discrepant(decisions)
    assert all(1 not in d.absorbed for d in decisions)


@needs_model
@pytest.mark.parametrize(
    "first, second, metric",
    [
        ("mean change from baseline in HbA1c", "change in HbA1c", "mean"),
        ("mean change from baseline in HbA1c", "glycated hemoglobin", "mean"),
        ("HbA1c", "HbA1c", None),
        ("change in HbA1c at 52 weeks", "change in HbA1c at 24 weeks", "mean"),
    ],
)
def test_reworded_report_at_another_registered_timepoint_is_absorbed(embedder, first, second, metric):
    regs = registered("mean change from baseline in HbA1c", "primary", "at 12, 24 and 52 weeks")
    reps = [reported(first, 0, "primary", "52 weeks", "mean"), reported(second, 1, "primary", "24 weeks", metric)]
    decisions = verdict.decide(regs, reps, embedder)
    assert categories(decisions) == [("P1", 0, Category.MATCHED_EXACT)]
    assert decisions[0].absorbed == (1,)
    assert not verdict.is_discrepant(decisions)


@needs_model
@pytest.mark.parametrize(
    "a, b",
    [
        ("rate of mortality", "rate of infection"),
        ("change from baseline to week 12 in pain", "change from baseline to week 12 in depression"),
        ("percentage of patients experiencing headache", "percentage of patients experiencing nausea"),
        ("patients achieving remission", "patients achieving response"),
    ],
)
def test_more_framing_patterns_do_not_create_matches(embedder, a, b):
    assert not matches(embedder, a, b)


def test_rate_of_is_framing_but_heart_rate_is_a_measure():
    assert verdict.matching_text("rate of infection") == "infection"
    assert verdict.matching_text("heart rate of at least 100 bpm") == "heart rate of at least 100 bpm"


@needs_model
@pytest.mark.parametrize(
    "a, b",
    [
        ("PASI 75 response", "PASI 90 response"),
        ("Proportion of patients with HbA1c < 7.0%", "Proportion of patients with HbA1c < 6.5%"),
        ("Proportion of participants with >= 5% weight loss", "Proportion of participants with >= 10% weight loss"),
        ("ACR 20 response", "ACR 50 response"),
        ("Grade 3 adverse events", "Grade 4 adverse events"),
    ],
)
def test_thresholds_inside_a_measure_keep_it_distinct(embedder, a, b):
    decisions = verdict.decide(registered(a), [reported(b, role="primary")], embedder)
    assert [c for _, _, c in categories(decisions)] == [Category.MISSING_PRIMARY, Category.NEW_PRIMARY]


@needs_model
@pytest.mark.parametrize(
    "measure, other",
    [
        ("Proportion of participants with >= 5% weight loss", "Proportion of participants with >= 10% weight loss"),
        ("Proportion of patients with HbA1c < 7.0%", "Proportion of patients with HbA1c < 6.5%"),
    ],
)
def test_a_different_threshold_is_never_absorbed_as_a_sibling_timepoint(embedder, measure, other):
    reg = registered(measure, time_frame="at 12 and 24 weeks")
    reports = [reported(measure, 0, role="primary", timepoint="12 weeks"), reported(other, 1, role="primary", timepoint="24 weeks")]
    decisions = verdict.decide(reg, reports, embedder)
    assert all(d.absorbed == () for d in decisions)
    assert verdict.is_discrepant(decisions)


@needs_model
@pytest.mark.parametrize(
    "a, b",
    [
        ("Number of Participants From Randomisation to First Occurrence of Non-fatal Myocardial Infarction",
         "Number of Participants From Randomisation to First Occurrence of Non-fatal Stroke"),
        ("Number of Participants From Randomisation to First Occurrence of Coronary Revascularisation",
         "Number of Participants From Randomisation to First Occurrence of Unstable Angina Requiring Hospitalisation"),
        ("Change from baseline to 12 weeks in systolic blood pressure", "Change from baseline to 12 weeks in blood glucose"),
        ("Change in body weight at 24 weeks", "Change in HbA1c at 24 weeks"),
    ],
)
def test_live_ctgov_framing_and_timepoint_phrases_do_not_create_matches(embedder, a, b):
    assert not matches(embedder, a, b)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("change from baseline to 12 weeks in systolic blood pressure", "systolic blood pressure"),
        ("pasi 75 response at week 16", "pasi 75 response"),
        ("hba1c < 6.5% at 12-month follow-up", "hba1c < 6.5%"),
        ("pain over 24 weeks", "pain"),
        ("adverse events during weeks 4 and 12", "adverse events"),
        ("2 hour postprandial glucose", "postprandial glucose"),
        ("pain 6 hours post-dose", "pain"),
    ],
)
def test_matching_text_strips_timepoints_but_keeps_measure_numbers(text, expected):
    assert verdict.matching_text(text) == expected


@needs_model
@pytest.mark.parametrize(
    "a, b",
    [
        ("HbA1c", "Proportion of patients with HbA1c < 7%"),
        ("Percentage of Participants Achieving HbA1c < 7.0%", "Proportion of patients with HbA1c < 7%"),
        ("ACR 20 response rate (95% CI)", "ACR 20 response"),
        ("SF-36 v2 physical component score", "SF-36 physical component score"),
        ("Change from baseline in PHQ-9 total score (0-27)", "Change in PHQ-9 total score"),
        ("Mean change in FEV1 in patients with type 2 diabetes", "Mean change in FEV1"),
        ("FEV1 with tiotropium 18 mcg", "FEV1"),
        ("HbA1c < 7.0% on 10 mg", "HbA1c < 7.0%"),
        ("FEV1 in adults aged 18-65 years", "FEV1"),
        ("HbA1c < 7.0%", "HbA1c < 7.0% (53 mmol/mol)"),
        ("Change From Baseline in DAS28 at Months 3, 6", "Change from baseline in DAS28 at 6 months"),
        ("Proportion of patients with weight loss over 24 weeks", "Proportion of patients with weight loss"),
        ("Proportion of patients with >= 50% pain reduction for > 30 minutes", "Proportion of patients with >= 50% pain reduction"),
        ("Proportion achieving HbA1c < 6.5% in patients with HbA1c >= 7% at baseline", "Proportion achieving HbA1c < 6.5%"),
        ("HbA1c < 7.0% (< 53 mmol/mol)", "HbA1c < 7.0%"),
        ("SF-36 physical component score", "SF-36 physical component score at 12 weeks"),
        ("Change in HbA1c at 26 weeks", "HbA1c change from baseline to week 26"),
    ],
)
def test_one_sided_or_equal_numbers_do_not_veto(embedder, a, b):
    trace = verdict.score_matrix(registered(a), [reported(b)], embedder)[0][0]
    assert trace.vetoed_by is None


@needs_model
def test_decimal_cutoffs_are_compared_whole(embedder):
    trace = verdict.score_matrix(
        registered("Proportion of patients achieving HbA1c < 6.5%"), [reported("Proportion of patients achieving HbA1c < 5.6%")], embedder
    )[0][0]
    assert trace.vetoed_by == "different_threshold"


def test_visit_numbers_are_timepoints():
    assert verdict.matching_text("change in hba1c at visit 4 week 24") == "hba1c"
    assert verdict.matching_text("change from baseline in das28 at months 3 6") == "das28"


@pytest.mark.parametrize("text", ["morning stiffness > 30 minutes", "> 30 mins", "> 30 seconds", "> 24h", "> 30-day"])
def test_durations_are_not_cutoffs(text):
    assert verdict.cutoffs(registered(text)[0]) == {}


def test_a_leading_timepoint_does_not_swallow_the_measure_number():
    assert verdict.matching_text("at week 12 6 minute walk distance") == "6 minute walk distance"


@pytest.mark.parametrize(
    "a, b",
    [
        ("DAS28 < 2.6.", "DAS28 < 3.2."),
        ("mRS <= 2.", "mRS <= 1."),
        ("PASI 75 and PASI 90", "PASI 75"),
        ("ACR 20 and ACR 50", "ACR 20"),
        ("grade 3 or grade 4 adverse events", "grade 4 adverse events"),
        ("HbA1c < 7.0% in patients with HbA1c >= 8.0% at baseline", "HbA1c < 8.0%"),
        ("HbA1c < 7.0%", "HbA1c > 8.0%"),
        ("HbA1c < 7.0%", "HbA1c >= 7.0%"),
        ("Weight loss >= 10%", "Weight loss < 5%"),
        ("mRS <= 2", "mRS > 2"),
        ("Grade 3/4 adverse events", "Grade 3 adverse events"),
        ("PASI 75/90", "PASI 75"),
    ],
)
def test_these_cutoff_pairs_veto(a, b):
    assert verdict.threshold_conflict(registered(a)[0], reported(b)) == "different_threshold"


def test_sentence_final_cutoff_is_read():
    assert verdict.cutoffs(registered("HbA1c < 7.")[0]) == {"below": frozenset({7.0})}


@pytest.mark.parametrize(
    "a, b",
    [
        ("Grade 3-4 adverse events", "Grade 3 or grade 4 adverse events"),
        ("Grade 3 to 4 adverse events", "grade 3/4 adverse events"),
        ("PASI 75 at week 16", "PASI 75 response at 16 weeks"),
        ("PASI 75 and 12 weeks", "PASI 75"),
        ("HbA1c < 7.0% in patients with HbA1c >= 8.0% at baseline", "HbA1c < 7.0%"),
    ],
)
def test_these_cutoff_pairs_do_not_veto(a, b):
    assert verdict.threshold_conflict(registered(a)[0], reported(b)) is None


@needs_model
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_a_demotion_declared_in_the_methods_survives_a_role_less_results_row(embedder, order):
    texts = {0: ("fertilization rate", "unspecified"), 1: ("fertilization rate", "secondary")}
    reps = [reported(texts[k][0], index, texts[k][1]) for index, k in enumerate(order)]
    decisions = verdict.decide(registered("Fertilization rate"), reps, embedder)
    assert [d.category for d in decisions] == [Category.PRIMARY_DEMOTED]
    assert verdict.is_discrepant(decisions)


@needs_model
def test_a_role_less_restatement_of_a_matched_outcome_is_not_new(embedder):
    reps = [reported("clinical pregnancy rate", 0, "secondary"), reported("clinical pregnancy rate", 1)]
    decisions = verdict.decide(registered("Clinical pregnancy rate", "secondary"), reps, embedder)
    assert categories(decisions) == [("S1", 0, Category.MATCHED_EXACT)]
    assert decisions[0].absorbed == (1,)


@needs_model
def test_a_restatement_with_a_conflicting_declared_role_stays_visible(embedder):
    reps = [reported("fertilization rate", 0), reported("fertilization rate", 1, "secondary"),
            reported("fertilization rate", 2, "primary")]
    decisions = verdict.decide(registered("Fertilization rate"), reps, embedder)
    assert categories(decisions) == [("P1", 2, Category.MATCHED_EXACT), (None, 1, Category.NEW_SECONDARY)]
    assert decisions[0].absorbed == (0,)


@needs_model
def test_conflicting_declared_roles_surface_even_when_the_role_less_copy_wins(embedder):
    reps = [reported("fertilization rate", 0, "unspecified", "12 weeks"), reported("fertilization rate", 1, "primary"),
            reported("fertilization rate", 2, "secondary")]
    decisions = verdict.decide(registered("Fertilization rate", "secondary", "12 weeks"), reps, embedder)
    assert verdict.is_discrepant(decisions)
    assert (None, 1, Category.NEW_PRIMARY) in categories(decisions)


@needs_model
def test_an_opposite_cutoff_is_not_a_restatement(embedder):
    reps = [reported("proportion of patients with HbA1c < 7%", 0),
            reported("proportion of patients with HbA1c >= 7%", 1, "secondary")]
    decisions = verdict.decide(registered("Proportion of patients with HbA1c < 7%"), reps, embedder)
    assert categories(decisions) == [("P1", 0, Category.MATCHED_EXACT), (None, 1, Category.NEW_SECONDARY)]


@needs_model
def test_an_ambiguous_restatement_does_not_depend_on_registry_order(embedder):
    p1, s1 = registered("HbA1c", "primary", "12 weeks", "P1"), registered("HbA1c", "secondary", "52 weeks", "S1")
    reps = [reported("HbA1c", 0, "unspecified", "12 weeks"), reported("HbA1c", 1, "unspecified", "52 weeks"),
            reported("HbA1c", 2, "secondary")]
    forward, backward = verdict.decide(p1 + s1, reps, embedder), verdict.decide(s1 + p1, reps, embedder)
    assert sorted(categories(forward), key=str) == sorted(categories(backward), key=str)
    assert not verdict.is_discrepant(forward)


@needs_model
def test_a_report_at_an_unregistered_timepoint_is_not_folded_into_a_timeless_match(embedder):
    reps = [reported("HbA1c", 0, "primary"), reported("HbA1c", 1, "unspecified", "26 weeks")]
    decisions = verdict.decide(registered("HbA1c", "primary", "12 weeks"), reps, embedder)
    assert (None, 1, Category.NEW_SECONDARY) in categories(decisions)


@needs_model
def test_a_copy_whose_metric_contradicts_the_registry_keeps_its_new_primary(embedder):
    reps = [reported("stroke", 0, "primary"), reported("stroke", 1, "primary", metric="time to event")]
    decisions = verdict.decide(registered("Proportion of patients with stroke"), reps, embedder)
    assert categories(decisions) == [("P1", 0, Category.MATCHED_EXACT), (None, 1, Category.NEW_PRIMARY)]


@needs_model
def test_a_copy_whose_metric_contradicts_the_registry_does_not_lend_its_role(embedder):
    reps = [reported("stroke", 0), reported("time to first stroke", 1, "secondary", metric="time to event")]
    decisions = verdict.decide(registered("Proportion of patients with stroke"), reps, embedder)
    assert categories(decisions) == [("P1", 0, Category.MATCHED_EXACT), (None, 1, Category.NEW_SECONDARY)]


class FixedCosine:
    """Every registered/reported pair gets the same cosine, so only the lexical side of the score can differ."""

    def __init__(self, cosine):
        self.cosine = cosine

    def embed(self, texts):
        # Two unit vectors per text pair would be overkill: row i . row j == cosine for i != j.
        n = len(texts)
        gram = np.full((n, n), self.cosine)
        np.fill_diagonal(gram, 1.0)
        return np.linalg.cholesky(gram + 1e-9 * np.eye(n))


NEAR_MISSES = [
    "complete response", "complete remission", "laboratory test", "time to complete questionnaire", "walking test",
]


@pytest.mark.parametrize("registered_measure", ["Time-trials", "Time-trials (Experimental Group)", "time trial"])
def test_a_time_trial_matches_a_timed_distance_test(registered_measure):
    # "time" and "time to" are framing, so without a shared concept the two measures share no scoring token and a
    # cosine alone (weight 0.55) cannot reach the 0.58 threshold.
    for reported_measure in ("time to complete 50 m swimming test", "time to complete the 100 meter swim"):
        trace = verdict.score_matrix(registered(registered_measure), [reported(reported_measure)], FixedCosine(0.65))[0][0]
        assert verdict.matchable(trace)


@pytest.mark.parametrize("reported_measure", NEAR_MISSES + ["time to first stroke", "time to complete the 6 minute walk test"])
def test_a_time_trial_does_not_match_other_measures_even_with_a_high_cosine(reported_measure):
    trace = verdict.score_matrix(registered("Time-trials"), [reported(reported_measure)], FixedCosine(0.85))[0][0]
    assert not verdict.matchable(trace)


def test_two_arms_of_one_measure_are_the_same_measure_text():
    arms = [verdict.matching_text(o.text) for o in registered("Pain (Placebo Group)") + registered("Pain (Sham Arm)")]
    assert arms[0] == arms[1] == "pain"


@needs_model
def test_a_time_trial_matches_a_timed_distance_test_with_the_real_embedder(embedder):
    assert matches(embedder, "time-trials", "time to complete 50 m swimming test")
    assert matches(embedder, "Time-trials (Placebo Group)", "time to complete 50 m swimming test")


@needs_model
@pytest.mark.parametrize("reported_measure", NEAR_MISSES)
def test_a_time_trial_does_not_match_a_near_miss_with_the_real_embedder(embedder, reported_measure):
    assert not matches(embedder, "time-trials", reported_measure)
    assert not matches(embedder, "Time-trials (Experimental Group)", reported_measure)


@needs_model
def test_nct03876145_ohss_rate_matches_registered_ohss_not_duration_of_stimulation(embedder, monkeypatch):
    monkeypatch.setenv("TRIALGUARD_EXTRACT_SAMPLES", "1")
    fixture = Path(__file__).parent / "fixtures" / "registry" / "ctgov_NCT03876145.json"
    record = registry.parse_study(json.loads(fixture.read_text(encoding="utf-8")), None)
    ids = ResolvedIds(nct_id=record.nct_id)
    extracted = (
        AlignedOutcome(
            outcome=ExtractedOutcome(
                measure="OHSS rate",
                metric="rate",
                reported_role="secondary",
                quote="The secondary outcomes included OHSS rate.",
                section="methods",
            ),
            quote_score=100.0,
            quote_start=0,
            quote_end=42,
        ),
        AlignedOutcome(
            outcome=ExtractedOutcome(
                measure="duration of ovarian stimulation",
                metric="mean",
                reported_role="unspecified",
                quote="There was a significant difference regarding duration of OS.",
                section="results",
            ),
            quote_score=100.0,
            quote_start=50,
            quote_end=110,
        ),
    )
    monkeypatch.setattr(pipeline, "resolve", lambda identifier, client: ids)
    monkeypatch.setattr(pipeline, "fetch_registry", lambda nct, client, date: record)
    monkeypatch.setattr(pipeline, "load_paper", lambda ids, client, pdf: Paper(source="oa_xml", text="x", sections=(), tables=()))
    monkeypatch.setattr(pipeline, "extract", lambda paper, llm: (extracted, Usage()))

    result = pipeline.audit(record.nct_id, client=None, llm=None, embedder=embedder)
    by_reg = {d.registered_id: d for d in result.decisions if d.registered_id is not None}
    assert by_reg["S1"].category == Category.MATCHED_EXACT
    assert by_reg["S1"].reported_index == 0
    assert by_reg["S1"].trace.base == pytest.approx(1.0)
    assert by_reg["P2"].category == Category.MISSING_PRIMARY
    assert (None, 1, Category.NEW_SECONDARY) in categories(result.decisions)


@needs_model
def test_a_statistical_test_annotation_does_not_make_a_restatement_new(embedder):
    reps = [
        reported("time to complete 100 m swimming test", 0),
        reported("time 100 m test (Friedman comparison across groups)", 1),
    ]
    decisions = verdict.decide(registered("Time-trials"), reps, embedder)
    assert categories(decisions) == [("P1", 0, Category.MATCHED_EXACT)]
    assert decisions[0].absorbed == (1,)


@needs_model
def test_a_comparison_that_names_a_record_is_not_stripped(embedder):
    reps = [
        reported("time to complete 100 m swimming test", 0),
        reported("time 100 m test compared to personal best record (Group A vs. Personal Record)", 1, kind="subgroup"),
    ]
    decisions = verdict.decide(registered("Time-trials"), reps, embedder)
    assert categories(decisions) == [("P1", 0, Category.MATCHED_EXACT), (None, 1, Category.REPORTED_NON_ENDPOINT)]
    assert decisions[0].absorbed == ()


@needs_model
def test_a_different_distance_is_not_a_statistical_test_restatement(embedder):
    reps = [
        reported("time to complete 100 m swimming test", 0),
        reported("time 50 m test (Friedman comparison across groups)", 1),
    ]
    decisions = verdict.decide(registered("Time-trials"), reps, embedder)
    assert (None, 1, Category.NEW_SECONDARY) in categories(decisions)
    assert all(d.absorbed == () for d in decisions)


@needs_model
def test_two_new_reports_of_one_measure_collapse_to_one_decision(embedder):
    reps = [reported("stimulation duration", 0), reported("duration of ovarian stimulation", 1)]
    decisions = verdict.decide(registered("Maternal age"), reps, embedder)
    assert [c for _, _, c in categories(decisions)] == [Category.MISSING_PRIMARY, Category.NEW_SECONDARY]
    new = [d for d in decisions if d.reported_index is not None]
    assert (new[0].reported_index, new[0].absorbed) == (0, (1,))


@needs_model
def test_two_new_reports_with_different_declared_roles_stay_distinct(embedder):
    reps = [reported("stimulation duration", 0, "primary"), reported("duration of ovarian stimulation", 1, "secondary")]
    decisions = verdict.decide(registered("Maternal age"), reps, embedder)
    assert {c for _, _, c in categories(decisions)} >= {Category.NEW_PRIMARY, Category.NEW_SECONDARY}


@needs_model
def test_two_new_reports_with_different_timepoints_stay_distinct(embedder):
    reps = [reported("HbA1c", 0, timepoint="12 weeks"), reported("HbA1c", 1, timepoint="24 weeks")]
    decisions = verdict.decide(registered("Maternal age"), reps, embedder)
    assert sum(d.category is Category.NEW_SECONDARY for d in decisions) == 2


@needs_model
def test_two_new_reports_with_different_metrics_stay_distinct(embedder):
    reps = [
        reported("serious adverse events", 0, metric="proportion"),
        reported("serious adverse events", 1, metric="number of episodes"),
    ]
    decisions = verdict.decide(registered("Maternal age"), reps, embedder)
    assert sum(d.category is Category.NEW_SECONDARY for d in decisions) == 2


@needs_model
def test_two_new_reports_with_different_thresholds_stay_distinct(embedder):
    reps = [
        reported("proportion of patients with HbA1c < 7%", 0),
        reported("proportion of patients with HbA1c < 6.5%", 1),
    ]
    decisions = verdict.decide(registered("Maternal age"), reps, embedder)
    assert sum(d.category is Category.NEW_SECONDARY for d in decisions) == 2


def test_two_new_reports_with_different_denominators_stay_distinct():
    assert not verdict.same_measure(reported("live birth rate/cycles"), reported("live birth rate/ET"))


def test_a_measure_named_after_a_statistical_test_keeps_its_name():
    assert "friedman" in verdict.comparison_tokens(reported("Friedman score"))
    assert not verdict.same_measure(reported("Friedman score"), reported("pain score"))


def test_relation_words_still_separate_two_measures():
    assert not verdict.same_measure(reported("pause before shock"), reported("pause after shock"))


def test_a_trailing_qualifier_is_not_silently_elided():
    assert not verdict.same_measure(
        reported("any target-vessel revascularization"), reported("target-vessel revascularization by CABG")
    )
    assert not verdict.same_measure(
        reported("number of obtained embryos"), reported("quality of obtained embryos")
    )


@pytest.mark.parametrize(
    "stated, matched",
    [
        ("all-cause mortality or stroke rate", "all-cause mortality rate"),
        ("death or myocardial infarction rate", "death rate"),
        ("postoperative pain at rest intensity", "postoperative pain intensity"),
        ("mortality and stroke rate", "mortality rate"),
        ("death/MI rate", "death rate"),
    ],
)
def test_a_composite_or_a_mid_phrase_modifier_is_not_the_simpler_measure(stated, matched):
    assert not verdict.same_measure(reported(stated), reported(matched))
    assert not verdict.same_measure(reported(matched), reported(stated))


def test_the_same_composite_in_another_word_order_is_one_measure():
    assert verdict.same_measure(reported("death or stroke rate"), reported("stroke or death rate"))


@needs_model
def test_a_composite_report_is_new_next_to_the_matched_simple_measure(embedder):
    reps = [reported("all-cause mortality rate", 0), reported("all-cause mortality or stroke rate", 1)]
    decisions = verdict.decide(registered("All-cause mortality rate"), reps, embedder)
    assert categories(decisions) == [("P1", 0, Category.MATCHED_EXACT), (None, 1, Category.NEW_SECONDARY)]
    assert decisions[0].absorbed == ()


@pytest.mark.parametrize(
    "stated, matched",
    [
        ("change in weight vs baseline", "weight"),
        ("Pain on movement vs pain at rest", "Pain on movement"),
        ("response rate vs placebo", "response rate vs active control"),
        ("response rate vs placebo", "response rate"),
        ("weight (change vs baseline)", "weight"),
        ("time 100 m test compared to personal best record", "time 100 m test"),
        ("walking speed 12 vs 24", "walking speed"),
    ],
)
def test_a_comparison_that_changes_or_names_the_measure_is_not_stripped(stated, matched):
    assert not verdict.same_measure(reported(stated), reported(matched))


@pytest.mark.parametrize(
    "stated",
    [
        "time 100 m test (Friedman comparison across groups)",
        "time 100 m test, Friedman test",
        "time 100 m test (Friedman, p = 0.003)",
        "time 100 m test comparison between groups",
        "time 100 m test (Wilcoxon signed-rank)",
        "time 100 m test (one-way ANOVA)",
    ],
)
def test_a_pure_analysis_annotation_is_stripped(stated):
    assert verdict.same_measure(reported(stated), reported("time 100 m test"))


@pytest.mark.parametrize(
    "a, b",
    [
        ("response rate vs placebo group", "response rate vs active group"),
        ("pain (placebo group)", "pain (treatment group)"),
        ("HbA1c at 12 weeks", "HbA1c at 24 weeks"),
        ("change from baseline to week 12 in HbA1c", "change from baseline to week 24 in HbA1c"),
        ("response rate vs Group B", "response rate vs Group C"),
        ("response rate (Group A vs. Group B)", "response rate (Group A vs. Group C)"),
        ("response rate (Group A vs. B)", "response rate (Group A vs. C)"),
        ("response rate vs group 1", "response rate vs group 2"),
        ("time to complete 100 m swimming test", "time to complete 100 m running test"),
        ("time to complete 100 m running test", "time 100 m test"),
    ],
)
def test_differing_arm_labels_timepoints_or_trial_kinds_are_not_one_measure(a, b):
    assert not verdict.same_measure(reported(a), reported(b))
    assert not verdict.same_measure(reported(b), reported(a))


@pytest.mark.parametrize(
    "stated",
    [
        "response rate (Friedman comparison across groups)",
        "response rate comparison between groups",
        "response rate, comparison across groups",
        "response rate (Kruskal-Wallis, p = 0.02)",
    ],
)
def test_an_unlabelled_group_comparison_is_still_an_analysis_annotation(stated):
    assert verdict.same_measure(reported(stated), reported("response rate"))


def test_a_swimming_test_is_still_the_same_measure_as_the_bare_timed_test():
    assert verdict.same_measure(reported("time to complete 50 m swimming test"), reported("time 50 m test"))


@needs_model
@pytest.mark.parametrize(
    "reps",
    [
        ["response rate vs placebo group", "response rate vs active group"],
        ["pain (placebo group)", "pain (treatment group)"],
        ["HbA1c at 12 weeks", "HbA1c at 24 weeks"],
        ["response rate vs Group B", "response rate vs Group C"],
        ["response rate (Group A vs. Group B)", "response rate (Group A vs. Group C)"],
        ["time to complete 100 m swimming test", "time to complete 100 m running test"],
    ],
)
def test_two_reports_that_differ_in_arm_timepoint_or_kind_are_never_absorbed(embedder, reps):
    stem = {"response": "Response rate", "pain": "Pain", "HbA1c": "HbA1c", "time": "Time-trials"}[reps[0].split()[0]]
    decisions = verdict.decide(registered(stem), [reported(m, i) for i, m in enumerate(reps)], embedder)
    assert all(d.absorbed == () for d in decisions)


def test_a_stat_test_name_inside_a_named_scale_is_kept():
    assert not verdict.same_measure(
        reported("Ataxia severity (Friedman Ataxia Rating Scale)"), reported("Ataxia severity")
    )
    assert "friedman" in verdict.comparison_tokens(reported("Ataxia severity (Friedman Ataxia Rating Scale)"))


def test_a_registry_acronym_is_expanded_before_restatement_comparison():
    outcomes = (RegisteredOutcome(id="S1", role="secondary", measure="Duration of ovarian stimulation (DOS)"),)
    definitions = canon.registry_acronym_definitions(outcomes)

    def with_definitions(measure, index):
        outcome = ExtractedOutcome(measure=measure, quote="q", section="results")
        return canon.canonicalize_reported(AlignedOutcome(outcome=outcome, quote_score=100), index, acronym_definitions=definitions)

    assert verdict.same_measure(with_definitions("duration of ovarian stimulation", 0), with_definitions("DOS", 1))


@needs_model
def test_a_bare_registry_acronym_report_is_a_restatement_of_the_matched_long_form(embedder):
    outcomes = (RegisteredOutcome(id="S1", role="secondary", measure="Duration of ovarian stimulation (DOS)"),)
    definitions = canon.registry_acronym_definitions(outcomes)
    regs = [c for o in outcomes for c in canon.canonicalize_registered(o, acronym_definitions=definitions)]
    reps = [
        canon.canonicalize_reported(
            AlignedOutcome(outcome=ExtractedOutcome(measure=m, quote="q", section="results"), quote_score=100),
            i, acronym_definitions=definitions,
        )
        for i, m in enumerate(["duration of ovarian stimulation", "DOS"])
    ]
    decisions = verdict.decide(regs, reps, embedder)
    assert categories(decisions) == [("S1", 0, Category.MATCHED_EXACT)]
    assert decisions[0].absorbed == (1,)


@needs_model
def test_conflicting_registry_acronym_does_not_match_a_bare_paper_acronym(embedder):
    outcomes = (
        RegisteredOutcome(id="P1", role="primary", measure="All Cause Mortality (ACM)"),
        RegisteredOutcome(id="S1", role="secondary", measure="Acute Cardiac Monitoring (ACM)"),
    )
    definitions = canon.registry_acronym_definitions(outcomes)
    regs = [c for o in outcomes for c in canon.canonicalize_registered(o, acronym_definitions=definitions)]
    outcome = ExtractedOutcome(measure="ACM", reported_role="unspecified", quote="q", section="results")
    reps = [canon.canonicalize_reported(AlignedOutcome(outcome=outcome, quote_score=100), 0, acronym_definitions=definitions)]
    decisions = verdict.decide(regs, reps, embedder)
    assert not any(d.registered_id == "P1" and d.category == Category.MATCHED_EXACT for d in decisions)
    assert verdict.is_discrepant(decisions)


DEMO_REGISTRY = [
    ("P1", "Time-trials (Experimental Group)"), ("P2", "Time-trials (Placebo Group)"), ("P3", "Time-trials (Sham Group)"),
    ("P4", "Change of Perceived exertion (Experimental Group)"), ("P5", "Change of Perceived exertion (Placebo group)"),
    ("P6", "Change of Perceived exertion (Sham group)"),
]
DEMO_REPORTED = [
    "time to complete 100 m swimming test", "time to complete 50 m swimming test",
    "Borg scale rating of perceived exertion", "Borg scale rating of perceived exertion at 100 m",
    "Borg scale rating of perceived exertion at 50 m",
]


def demo_decisions(embedder, reported_measures=DEMO_REPORTED):
    time_frame = "through study completion, an average of 4 months"
    regs = [c for sid, m in DEMO_REGISTRY for c in registered(m, sid=sid, time_frame=time_frame)]
    reps = [reported(m, i) for i, m in enumerate(reported_measures)]
    return verdict.decide(regs, reps, embedder)


def check_demo(decisions):
    by_id = {d.registered_id: d for d in decisions}
    assert by_id["P3"].category is Category.REPORTED_FOR_ALL_ARMS
    assert by_id["P3"].reported_index in (0, 1) and not by_id["P3"].major
    assert {by_id[p].category for p in ("P1", "P2", "P4", "P5", "P6")} == {Category.MATCHED_EXACT}
    assert not verdict.is_discrepant(decisions)


def test_the_demo_trial_sham_arm_time_trial_is_reported_for_all_arms():
    check_demo(demo_decisions(FixedCosine(0.65)))


@needs_model
def test_the_demo_trial_sham_arm_time_trial_is_reported_for_all_arms_with_the_real_embedder(embedder):
    check_demo(demo_decisions(embedder))


def test_the_demo_arms_stay_missing_when_the_paper_reports_neither_time_trial():
    decisions = demo_decisions(FixedCosine(0.65), DEMO_REPORTED[2:])
    by_id = {d.registered_id: d.category for d in decisions}
    assert {by_id["P1"], by_id["P2"], by_id["P3"]} == {Category.MISSING_PRIMARY}
    assert verdict.is_discrepant(decisions)


@pytest.mark.parametrize(
    "a, b",
    [
        ("pain at 2 hours", "pain at 24 hours"),
        ("pain at 36 hours", "pain at 48 hours"),
        ("response rate vs group one", "response rate vs group two"),
        ("response rate vs Group P", "response rate"),
        ("response rate (Group A vs. Group B)", "response rate vs. Group B"),
        ("pain at baseline", "pain"),
        ("pain at hour 2", "pain at hour 24"),
        ("pain at hr 2", "pain at hr 24"),
        ("pain over 0 to 24 hours", "pain at 24 hours"),
        ("pain at 2 to 6 hours", "pain at 6 hours"),
        ("pain at 2 and 4 hours", "pain at 4 hours"),
        ("response rate vs test group", "response rate"),
        ("response rate vs the test group", "response rate"),
    ],
)
def test_distinct_hours_arms_and_baseline_stay_distinct_measures(a, b):
    assert not verdict.same_measure(reported(a), reported(b))


@pytest.mark.parametrize(
    "stated",
    ["response rate (one-way ANOVA)", "response rate (Friedman, p = 0.003)", "response rate (two way comparison)"],
)
def test_analysis_names_and_p_values_still_strip(stated):
    assert verdict.same_measure(reported(stated), reported("response rate"))
