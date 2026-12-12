"""FR-5 acceptance: equivalence, conflicts, timepoints, metric classes, composites."""

from __future__ import annotations

import pytest

from trialguard.canon import (
    canonicalize_registered,
    canonicalize_reported,
    conflict,
    is_component_of,
    metric_class,
    timepoint_days,
)
from trialguard.models import (
    AlignedOutcome,
    CanonicalOutcome,
    ExtractedOutcome,
    MetricClass,
    RegisteredOutcome,
)

EQUIVALENT_PAIRS = [
    ("MACE", "major adverse cardiovascular events"),
    ("HbA1c", "glycated hemoglobin"),
    ("BP", "blood pressure"),
    ("QoL", "quality of life"),
    ("PFS", "progression-free survival"),
    ("OS", "overall survival"),
    ("SBP", "systolic blood pressure"),
    ("DBP", "diastolic blood pressure"),
    ("LDL-C", "LDL cholesterol"),
    ("HDL-C", "HDL cholesterol"),
    ("eGFR", "estimated glomerular filtration rate"),
    ("FEV1", "forced expiratory volume in 1 second"),
    ("SAEs", "serious adverse events"),
    ("AEs", "adverse events"),
    ("myocardial infarction", "heart attack"),
    ("stroke", "cerebrovascular accident"),
    ("all-cause mortality", "death from any cause"),
    ("cardiovascular death", "CV death"),
    ("PHQ-9", "patient health questionnaire 9"),
    ("HADS", "hospital anxiety and depression scale"),
    ("SF-36", "short form 36 health survey"),
    ("EQ-5D", "EuroQol 5 dimension"),
    (
        "proportion of patients with serious adverse event",
        "percentage of participants with serious adverse events",
    ),
    ("mean change in HbA1c from baseline", "change in HbA1c from baseline, mean"),
    ("hospitalisations for heart failure", "hospitalisation for heart failure"),
    ("incidence of hypoglycaemia", "incidence of hypoglycemia"),
    ("time to first hospitalisation", "time to first hospitalization"),
    ("acute exacerbations of COPD", "acute exacerbation of chronic obstructive pulmonary disease"),
    ("CKD", "chronic kidney disease"),
    ("major adverse cardiac event", "MACE"),
    ("VAS pain score", "visual analogue scale pain score"),
    ("NRS", "numeric rating scale"),
    ("number of exacerbations per patient", "exacerbations per patient"),
    ("incidence of stroke", "stroke incidence"),
    ("NYHA class", "new york heart association class"),
]

CONFLICT_PAIRS = [
    (
        "all-cause mortality",
        "cardiovascular mortality",
        "all_cause_vs_cardiovascular_mortality",
    ),
    ("CV mortality", "death from any cause", "all_cause_vs_cardiovascular_mortality"),
    ("all-cause mortality", "cancer-specific mortality", "all_cause_vs_cancer_mortality"),
    ("systolic blood pressure", "diastolic blood pressure", "systolic_vs_diastolic"),
    ("change in SBP", "change in DBP", "systolic_vs_diastolic"),
    ("overall survival", "progression-free survival", "overall_vs_progression_free_survival"),
    ("OS", "PFS", "overall_vs_progression_free_survival"),
    ("overall survival", "disease-free survival", "overall_vs_progression_free_survival"),
    (
        "fasting plasma glucose",
        "2-hour postprandial glucose",
        "fasting_vs_postprandial_glucose",
    ),
    ("fasting glucose", "post-load glucose", "fasting_vs_postprandial_glucose"),
    ("LDL-C", "HDL-C", "ldl_vs_hdl_cholesterol"),
    ("LDL cholesterol", "HDL cholesterol", "ldl_vs_hdl_cholesterol"),
    (
        "incidence of myocardial infarction",
        "recurrence of myocardial infarction",
        "incidence_vs_recurrence",
    ),
    ("serious adverse events", "adverse events", "serious_vs_nonserious_adverse_events"),
    ("efficacy endpoint", "safety endpoint", "efficacy_vs_safety"),
]

TIMEPOINTS = [
    ("at 3, 6 and 12 months", [91, 183, 365]),
    ("Baseline, week 12", [84]),
    ("24 hours", [1]),
    ("day 28", [28]),
    ("week 52", [364]),
    ("up to 30 days", [30]),
    ("during hospital stay", []),
    ("baseline", []),
    ("2 years", [730]),
    ("day 1 to day 28", [1, 28]),
    ("at 30 days and 12 months", [30, 365]),
    ("month 6", [183]),
    ("48 hours", [2]),
    ("at 6 and 12 months", [183, 365]),
]

METRICS = [
    ("proportion of patients achieving response", MetricClass.BINARY),
    ("percentage with HbA1c < 7%", MetricClass.BINARY),
    ("incidence of stroke", MetricClass.BINARY),
    ("number of participants with serious adverse events", MetricClass.BINARY),
    ("mean change from baseline in LDL cholesterol", MetricClass.CONTINUOUS),
    ("score on PHQ-9", MetricClass.CONTINUOUS),
    ("serum creatinine concentration", MetricClass.CONTINUOUS),
    ("time to first hospitalisation", MetricClass.TIME_TO_EVENT),
    ("hazard ratio for death", MetricClass.TIME_TO_EVENT),
    ("event-free survival", MetricClass.TIME_TO_EVENT),
    ("number of exacerbations per patient", MetricClass.COUNT),
    ("number of episodes of hypoglycaemia", MetricClass.COUNT),
    ("odds ratio for response", MetricClass.BINARY),
    ("rate of hospitalisation", MetricClass.BINARY),
    ("", MetricClass.UNKNOWN),
]


def registered(measure: str, oid: str = "P1", role: str = "primary", **kwargs) -> CanonicalOutcome:
    outcome = RegisteredOutcome(id=oid, role=role, measure=measure, **kwargs)
    return canonicalize_registered(outcome)[0]


def reported(measure: str, index: int = 0, metric: str | None = None, timepoint: str | None = None) -> CanonicalOutcome:
    aligned = AlignedOutcome(
        outcome=ExtractedOutcome(
            measure=measure,
            metric=metric,
            timepoint_raw=timepoint,
            reported_role="primary",
            quote="q",
            section="results",
        ),
        quote_score=99.0,
        quote_start=0,
    )
    return canonicalize_reported(aligned, index)


@pytest.mark.parametrize(("left", "right"), EQUIVALENT_PAIRS)
def test_equivalence_pairs_share_tokens_and_are_not_vetoed(left: str, right: str) -> None:
    a, b = registered(left, "P1"), registered(right, "P2")
    assert a.tokens == b.tokens, f"{a.text!r} != {b.text!r}"
    assert conflict(a, b) is None


@pytest.mark.parametrize(("left", "right", "rule"), CONFLICT_PAIRS)
def test_conflict_pairs_name_their_rule(left: str, right: str, rule: str) -> None:
    a, b = registered(left, "P1"), registered(right, "P2")
    assert conflict(a, b) == rule
    assert conflict(b, a) == rule


def test_equivalent_pairs_are_never_vetoed() -> None:
    for left, right in EQUIVALENT_PAIRS:
        a, b = registered(left, "P1"), registered(right, "P2")
        assert conflict(a, b) is None, (left, right)


@pytest.mark.parametrize(("text", "days"), TIMEPOINTS)
def test_timepoint_days(text: str, days: list[int]) -> None:
    assert timepoint_days(text) == days


@pytest.mark.parametrize(("text", "expected"), METRICS)
def test_metric_class(text: str, expected: MetricClass) -> None:
    assert metric_class(text) is expected


def test_registered_multi_timepoint_splits_into_one_item_per_timepoint() -> None:
    items = canonicalize_registered(
        RegisteredOutcome(id="P1", role="primary", measure="MACE", time_frame="at 3, 6 and 12 months")
    )
    assert [item.timepoint_days for item in items] == [91, 183, 365]
    assert {item.source_id for item in items} == {"P1"}
    assert {item.side for item in items} == {"registered"}
    assert {item.role for item in items} == {"primary"}
    assert {item.text for item in items} == {"major adverse cardiovascular events"}
    assert all(item.is_composite for item in items)


def test_baseline_is_not_an_outcome_timepoint() -> None:
    items = canonicalize_registered(
        RegisteredOutcome(id="S1", role="secondary", measure="HbA1c", time_frame="Baseline, week 12")
    )
    assert len(items) == 1
    assert items[0].timepoint_days == 84


@pytest.mark.parametrize("time_frame", ["", "during hospital stay", "single"])
def test_missing_or_unparseable_timeframe_yields_one_item_with_none(time_frame: str) -> None:
    items = canonicalize_registered(
        RegisteredOutcome(id="S2", role="secondary", measure="all-cause mortality", time_frame=time_frame)
    )
    assert len(items) == 1
    assert items[0].timepoint_days is None


def test_description_is_only_a_fallback_for_measure_text() -> None:
    # The registered measure is authoritative; description is used only when
    # the measure is empty, so it never overrides the promised endpoint.
    fallback = canonicalize_registered(
        RegisteredOutcome(
            id="S3",
            role="secondary",
            measure="",
            description="all-cause mortality",
            time_frame="week 12",
        )
    )[0]
    assert "mortality" in fallback.tokens

    preferred = canonicalize_registered(
        RegisteredOutcome(
            id="S3",
            role="secondary",
            measure="MACE",
            description="all-cause mortality",
            time_frame="week 12",
        )
    )[0]
    assert "major" in preferred.tokens
    assert "mortality" not in preferred.tokens


def test_reported_canonicalization_uses_source_id_role_metric_and_timepoint() -> None:
    item = reported("HbA1c", index=4, metric="mean change", timepoint="week 12")
    assert item.source_id == "R4"
    assert item.side == "reported"
    assert item.role == "primary"
    assert item.metric_class is MetricClass.CONTINUOUS
    assert item.timepoint_days == 84
    assert "glycated" in item.tokens


def test_reported_metric_falls_back_to_measure_and_timepoint_keeps_first() -> None:
    item = reported("time to first event", metric=None, timepoint="at 6 and 12 months")
    assert item.metric_class is MetricClass.TIME_TO_EVENT
    assert item.timepoint_days == 183


def test_tokens_drop_stopwords() -> None:
    item = registered("proportion of patients with a serious adverse event")
    assert {"of", "with", "a", "the"} & item.tokens == set()
    assert {"proportion", "patient", "serious", "adverse", "event"} <= item.tokens


def test_conflict_is_silent_when_one_side_is_silent() -> None:
    assert conflict(registered("all-cause mortality"), registered("quality of life", "P2")) is None


def test_mace_components_cover_its_parts() -> None:
    mace = registered("MACE")
    assert mace.is_composite
    for part_text in (
        "myocardial infarction",
        "stroke",
        "cardiovascular death",
        "urgent revascularisation",
        "hospitalisation for unstable angina",
    ):
        assert is_component_of(mace, registered(part_text, "S1")), part_text
    assert not is_component_of(mace, registered("all-cause mortality", "S2"))


def test_macce_components_include_revascularisation() -> None:
    macce = registered("MACCE")
    assert macce.is_composite
    assert "revascularisation" in macce.components


def test_composite_phrase_is_parsed_from_measure() -> None:
    item = registered("composite of myocardial infarction, stroke and cardiovascular death")
    assert item.is_composite
    assert {"myocardial infarction", "stroke", "cardiovascular death"} <= item.components


def test_reported_composite_is_flagged_too() -> None:
    item = reported("MACE", index=2)
    assert item.is_composite
    assert is_component_of(item, reported("stroke", index=3))


def test_plain_outcome_is_not_a_composite_and_has_no_components() -> None:
    item = registered("systolic blood pressure")
    assert not item.is_composite
    assert item.components == frozenset()
    assert not is_component_of(item, registered("stroke", "S1"))
