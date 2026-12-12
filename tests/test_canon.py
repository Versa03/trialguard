"""FR-5 acceptance: equivalence, conflicts, timepoints, metric classes, composites."""

from __future__ import annotations

import pytest

from trialguard.canon import (
    _inline_acronym_definitions,
    _singular,
    canonicalize_registered,
    canonicalize_reported,
    conflict,
    is_component_of,
    metric_class,
    registry_acronym_definitions,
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
    ("major adverse cardiac events", "major adverse cardiac event"),
    ("VAS pain score", "visual analogue scale pain score"),
    ("NRS", "numeric rating scale"),
    ("number of exacerbations per patient", "exacerbations per patient"),
    ("incidence of stroke", "stroke incidence"),
    ("NYHA class", "new york heart association class"),
    ("urgent revascularization", "urgent revascularisation"),
    ("hospitalizations", "hospitalisations"),
    ("hemorrhages", "haemorrhages"),
    ("anemia", "anaemia"),
    ("edema", "oedema"),
    ("ischemic stroke", "ischaemic stroke"),
    ("randomization", "randomisation"),
    ("tumor size", "tumour size"),
    ("esophageal cancer", "oesophageal cancer"),
    ("pediatric patients", "paediatric patients"),
    ("acute kidney injury", "acute renal failure"),
    ("rehospitalisation", "readmission"),
    ("bleeding", "haemorrhage"),
    ("death", "mortality"),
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
    ("serious adverse events", "non-serious adverse events", "serious_vs_nonserious_adverse_events"),
    ("SAEs", "nonserious adverse event", "serious_vs_nonserious_adverse_events"),
    ("efficacy endpoint", "safety endpoint", "efficacy_vs_safety"),
    ("fatal myocardial infarction", "non-fatal myocardial infarction", "fatal_vs_nonfatal"),
    ("fatal stroke", "nonfatal stroke", "fatal_vs_nonfatal"),
    ("ischaemic stroke", "haemorrhagic stroke", "ischaemic_vs_haemorrhagic_stroke"),
    ("major bleeding", "minor bleeding", "major_vs_minor_bleeding"),
    ("total cholesterol", "LDL cholesterol", "total_vs_ldl_hdl_cholesterol"),
    ("total cholesterol", "HDL cholesterol", "total_vs_ldl_hdl_cholesterol"),
    (
        "all-cause mortality",
        "hospitalisation for heart failure",
        "mortality_vs_hospitalisation",
    ),
    ("death", "hospitalisation", "mortality_vs_hospitalisation"),
    # Wave-5 blocker: shared clinical context words ("disease", "2",
    # "treatment", "high", "cardiovascular") must not cancel a veto.
    (
        "Overall survival in patients with metastatic disease",
        "Progression-free survival in patients with metastatic disease",
        "overall_vs_progression_free_survival",
    ),
    (
        "Overall survival in coronary artery disease",
        "Event-free survival in coronary artery disease",
        "overall_vs_progression_free_survival",
    ),
    (
        "Fasting plasma glucose in type 2 diabetes",
        "Postprandial plasma glucose in type 2 diabetes",
        "fasting_vs_postprandial_glucose",
    ),
    (
        "All-cause mortality in patients with cardiovascular disease",
        "Cardiovascular mortality in patients with cardiovascular disease",
        "all_cause_vs_cardiovascular_mortality",
    ),
    (
        "LDL cholesterol in high-risk patients",
        "HDL cholesterol in high-risk patients",
        "ldl_vs_hdl_cholesterol",
    ),
    ("Treatment efficacy", "Treatment toxicity", "efficacy_vs_safety"),
    (
        "Treatment-emergent adverse events",
        "Efficacy of drug X",
        "efficacy_vs_safety",
    ),
    ("Safety of treatment", "Treatment response", "efficacy_vs_safety"),
    (
        "Total cardiovascular mortality",
        "All-cause mortality",
        "all_cause_vs_cardiovascular_mortality",
    ),
]

# Wave-1 dual-concept repros. Every one of these fired a veto on f896783 when
# compared with itself (or with its equivalent partner).
DUAL_CONCEPT_TEXTS = [
    "systolic and diastolic blood pressure",
    "safety and efficacy of drug X",
    "incidence of recurrent stroke",
    "LDL and HDL cholesterol",
    "incidence of relapse",
]
DUAL_CONCEPT_PAIRS = [
    ("systolic and diastolic blood pressure", "systolic and diastolic blood pressure"),
    ("safety and efficacy of drug X", "safety and efficacy of drug X"),
    ("incidence of recurrent stroke", "incidence of recurrent stroke"),
    ("LDL and HDL cholesterol", "LDL and HDL cholesterol"),
    ("incidence of relapse", "incidence of relapse"),
    ("incidence of relapse", "relapse rate"),
]

SINGULARS = [
    ("diseases", "disease"),
    ("doses", "dose"),
    ("responses", "response"),
    ("relapses", "relapse"),
    ("cases", "case"),
    ("causes", "cause"),
    ("diagnoses", "diagnosis"),
    ("metastases", "metastasis"),
    ("analyses", "analysis"),
    ("processes", "process"),
    ("diabetes", "diabetes"),
    ("status", "status"),
    ("process", "process"),
    ("analysis", "analysis"),
    ("aids", "aids"),
    ("sepsis", "sepsis"),
    ("pancreatitis", "pancreatitis"),
    ("mass", "mass"),
    ("glasses", "glasses"),
]

TIMEPOINTS = [
    ("12-month", [365]),
    ("6-month", [183]),
    ("24-week", [168]),
    ("30-day", [30]),
    ("2-year", [730]),
    ("24-hour", [1]),
    ("12-month follow-up", [365]),
    ("a 6-month visit", [183]),
    ("Months 11 and 12", [335, 365]),
    ("Weeks 24 and 26", [168, 182]),
    ("Weeks 50 and 52", [350, 364]),
    ("Days 28 and 30", [28, 30]),
    ("Days 10, 11, 12, 13, 14", [10, 11, 12, 13, 14]),
    ("Weeks: 4, 12 and 24.", [28, 84, 168]),
    ("30d, 6m, 12m, 2yr", [30, 183, 365, 730]),
    ("Phase 2 H", []),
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
    ("1.5 years", [548]),
    ("2.5 months", [76]),
    ("weeks 4, 8, and 12", [28, 56, 84]),
    ("days 7, 14, and 28", [7, 14, 28]),
    ("Day 1 to 28", [1, 28]),
    ("Weeks 4 to 24", [28, 168]),
    ("Visit 3 (week 12)", [84]),
    ("Phase 3, 12 months", [365]),
    ("SF-36, week 12", [84]),
    ("24 weeks (6 months)", [168]),
    ("12 months (1 year)", [365]),
    ("30 days, 6 months", [30, 183]),
    ("12 months, 2 years", [365, 730]),
    ("Baseline (day 0) to week 24", [168]),
    ("at 12 wks", [84]),
    ("6 mos", [183]),
    ("2 yrs", [730]),
    ("6 hours", [1]),
    # Wave-5 should-fix: a parenthetical restatement collapses into the
    # timepoint it follows, never into a later distinct timepoint.
    ("24 weeks (6 months) and 26 weeks", [168, 182]),
    ("12 months (52 weeks) and 13 months", [365, 396]),
    ("Weeks 12 (3 months) and 13", [84, 91]),
    # Wave-5 nit: "m2" (body-surface area) is not a month.
    ("1.73m2", []),
]

METRICS = [
    # Live CT.gov wave-4 repros: binary framing outranks a continuous noun
    # that sits inside the condition.
    (
        "Percentage of Participants With an HbA1c target value of < 7.0% or \u2264 6.5%",
        MetricClass.BINARY,
    ),
    (
        "Number of Participants From Randomisation to First Occurrence of Onset of "
        "Persistent 50% or More Reduction in eGFR",
        MetricClass.BINARY,
    ),
    ("Percentage of Participants With eGFR Decline >= 40%", MetricClass.BINARY),
    ("Proportion of Participants With a >= 40% Reduction in eGFR", MetricClass.BINARY),
    ("Proportion of Participants With Onset of Persistent eGFR Reduction", MetricClass.BINARY),
    ("Proportion of Participants With a Change in POPC Score", MetricClass.BINARY),
    ("Proportion of Participants With a Change in PCPC Score", MetricClass.BINARY),
    ("Proportion of participants with >= 50% change in pain score", MetricClass.BINARY),
    ("Percentage of patients achieving a >= 2-point change in score", MetricClass.BINARY),
    ("Proportion of participants with HbA1c level < 7%", MetricClass.BINARY),
    # Plural forms of continuous nouns.
    ("HbA1c levels", MetricClass.CONTINUOUS),
    ("Pain scores", MetricClass.CONTINUOUS),
    ("Plasma concentrations", MetricClass.CONTINUOUS),
    ("Blood glucose values", MetricClass.CONTINUOUS),
    ("proportion of patients achieving response", MetricClass.BINARY),
    ("percentage with HbA1c < 7%", MetricClass.BINARY),
    ("incidence of stroke", MetricClass.BINARY),
    ("number of participants with serious adverse events", MetricClass.BINARY),
    ("risk of stroke", MetricClass.BINARY),
    ("odds ratio for response", MetricClass.BINARY),
    ("response rate", MetricClass.BINARY),
    ("remission", MetricClass.BINARY),
    ("rate of hospitalisation", MetricClass.BINARY),
    ("mean change from baseline in LDL cholesterol", MetricClass.CONTINUOUS),
    ("Mean change in HbA1c (%)", MetricClass.CONTINUOUS),
    ("Change in LVEF (%)", MetricClass.CONTINUOUS),
    ("FEV1 (% predicted)", MetricClass.CONTINUOUS),
    ("Percentage change in LDL cholesterol", MetricClass.CONTINUOUS),
    ("Change in HbA1c", MetricClass.CONTINUOUS),
    ("Change in HbA1c from baseline", MetricClass.CONTINUOUS),
    ("Change in systolic blood pressure", MetricClass.CONTINUOUS),
    ("eGFR", MetricClass.CONTINUOUS),
    ("Estimated glomerular filtration rate", MetricClass.CONTINUOUS),
    ("Heart rate", MetricClass.CONTINUOUS),
    ("respiratory rate", MetricClass.CONTINUOUS),
    ("score on PHQ-9", MetricClass.CONTINUOUS),
    ("serum creatinine concentration", MetricClass.CONTINUOUS),
    ("Change in tumour size by RECIST", MetricClass.CONTINUOUS),
    ("Annualized relapse rate", MetricClass.COUNT),
    ("time to first hospitalisation", MetricClass.TIME_TO_EVENT),
    ("hazard ratio for death", MetricClass.TIME_TO_EVENT),
    ("event-free survival", MetricClass.TIME_TO_EVENT),
    ("number of exacerbations per patient", MetricClass.COUNT),
    ("number of episodes of hypoglycaemia", MetricClass.COUNT),
    # Wave-5 nit: strong binary framing outranks the "episodes of" count phrase.
    (
        "Percentage of participants with episodes of hypoglycemia",
        MetricClass.BINARY,
    ),
    ("", MetricClass.UNKNOWN),
]


def registered(measure: str, oid: str = "P1", role: str = "primary", **kwargs) -> CanonicalOutcome:
    outcome = RegisteredOutcome(id=oid, role=role, measure=measure, **kwargs)
    return canonicalize_registered(outcome)[0]


def reported(
    measure: str,
    index: int = 0,
    metric: str | None = None,
    timepoint: str | None = None,
    quote: str = "q",
) -> CanonicalOutcome:
    aligned = AlignedOutcome(
        outcome=ExtractedOutcome(
            measure=measure,
            metric=metric,
            timepoint_raw=timepoint,
            reported_role="primary",
            quote=quote,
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


def test_identical_outcomes_are_never_vetoed() -> None:
    texts = {text for pair in EQUIVALENT_PAIRS for text in pair}
    texts |= {left for left, _, _ in CONFLICT_PAIRS}
    texts |= {right for _, right, _ in CONFLICT_PAIRS}
    texts |= set(DUAL_CONCEPT_TEXTS)
    for text in sorted(texts):
        item = registered(text)
        assert conflict(item, item) is None, text


@pytest.mark.parametrize(("left", "right"), DUAL_CONCEPT_PAIRS)
def test_dual_concept_outcomes_are_never_vetoed(left: str, right: str) -> None:
    assert conflict(registered(left, "P1"), registered(right, "P2")) is None


@pytest.mark.parametrize(("word", "expected"), SINGULARS)
def test_singular_handles_es_and_ses_nouns(word: str, expected: str) -> None:
    assert _singular(word) == expected


def test_major_or_minor_bleeding_is_not_a_conflict() -> None:
    # A side that names both concepts is not a major-vs-minor distinction.
    assert (
        conflict(registered("Major or minor bleeding"), registered("Major bleeding", "P2"))
        is None
    )


def test_non_serious_adverse_events_do_not_match_plain_adverse_events() -> None:
    assert conflict(registered("non-serious adverse events"), registered("adverse events", "P2")) is None


def test_conflict_is_silent_when_one_side_is_silent() -> None:
    assert conflict(registered("all-cause mortality"), registered("quality of life", "P2")) is None


@pytest.mark.parametrize(("text", "days"), TIMEPOINTS)
def test_timepoint_days(text: str, days: list[int]) -> None:
    assert timepoint_days(text) == days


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


@pytest.mark.parametrize(("text", "expected"), METRICS)
def test_metric_class(text: str, expected: MetricClass) -> None:
    assert metric_class(text) is expected


def test_registered_metric_falls_back_to_description() -> None:
    item = registered("HbA1c", description="mean change from baseline")
    assert item.metric_class is MetricClass.CONTINUOUS


def test_reported_metric_falls_back_to_measure() -> None:
    item = reported("Change in systolic blood pressure", metric="mmHg")
    assert item.metric_class is MetricClass.CONTINUOUS


def test_registered_metric_does_not_use_description_when_measure_is_recognised() -> None:
    item = registered("incidence of stroke", description="mean change from baseline")
    assert item.metric_class is MetricClass.BINARY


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


def test_reported_timepoint_keeps_the_latest_not_the_first() -> None:
    item = reported("time to first event", metric=None, timepoint="at 6 and 12 months")
    assert item.metric_class is MetricClass.TIME_TO_EVENT
    assert item.timepoint_days == 365


def test_reported_timepoint_is_never_zero() -> None:
    item = reported("HbA1c", timepoint="Baseline (day 0)")
    assert item.timepoint_days is None


def test_tokens_drop_stopwords() -> None:
    item = registered("proportion of patients with a serious adverse event")
    assert {"of", "with", "a", "the"} & item.tokens == set()
    assert {"proportion", "patient", "serious", "adverse", "event"} <= item.tokens


def test_mace_components_cover_its_parts() -> None:
    mace = registered("MACE")
    assert mace.is_composite
    for part_text in (
        "myocardial infarction",
        "stroke",
        "cardiovascular death",
        "urgent revascularisation",
        "urgent revascularization",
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
    assert {"myocardial infarction", "stroke", "cardiovascular mortality"} <= item.components


def test_composite_label_before_colon_is_stripped() -> None:
    item = registered("Primary composite outcome: MI, stroke, or CV death")
    assert item.is_composite
    for part in ("myocardial infarction", "stroke", "cardiovascular death"):
        assert is_component_of(item, registered(part, "S1")), part


def test_composite_of_x_or_y_is_a_composite() -> None:
    item = registered("composite of myocardial infarction or stroke")
    assert item.is_composite
    assert {"myocardial infarction", "stroke"} <= item.components


def test_composite_components_are_not_parsed_from_description_prose() -> None:
    item = registered(
        "Composite of MI, stroke, and CV death",
        description="Events were adjudicated centrally. Death adjudicated by committee.",
    )
    assert item.is_composite
    assert is_component_of(item, registered("myocardial infarction", "S1"))
    assert not any("adjudicated" in component for component in item.components)


def test_mace_in_description_is_detected() -> None:
    item = registered("primary endpoint", description="The primary endpoint was MACE.")
    assert item.is_composite
    assert is_component_of(item, registered("stroke", "S1"))


def test_composite_sentence_in_description_is_parsed() -> None:
    item = registered("", description="Composite of stroke or death. Events were reviewed centrally.")
    assert item.is_composite
    assert "stroke" in item.components
    assert not any("reviewed" in component for component in item.components)


def test_reported_composite_is_flagged_too() -> None:
    item = reported("MACE", index=2)
    assert item.is_composite
    assert is_component_of(item, reported("stroke", index=3))


def test_reported_composite_is_read_from_quote_when_measure_is_generic() -> None:
    item = reported(
        "primary composite outcome",
        timepoint="week 12",
        quote="The primary composite outcome was myocardial infarction or stroke",
    )
    assert item.is_composite
    assert is_component_of(item, reported("myocardial infarction", index=3))


def test_plain_outcome_is_not_a_composite_and_has_no_components() -> None:
    item = registered("systolic blood pressure")
    assert not item.is_composite
    assert item.components == frozenset()
    assert not is_component_of(item, registered("stroke", "S1"))


@pytest.mark.parametrize(
    ("text", "expected", "forbidden"),
    [
        ("oral drug per os", "per os", "overall survival"),
        ("visual acuity (OS)", "visual acuity", "overall survival"),
        ("SF-36 BP", "bodily pain", "blood pressure"),
        ("SF-36 bodily pain (BP)", "bodily pain", "blood pressure"),
        ("BCVA in OS", "bcva", "overall survival"),
        (
            "Assisted reproductive technology (ART)",
            "assisted reproductive technology",
            "antiretroviral",
        ),
        ("cost cap", "cost cap", "community acquired pneumonia"),
        ("state of the art", "state of the art", "antiretroviral"),
    ],
)
def test_short_acronyms_do_not_expand_in_lowercase_context(
    text: str, expected: str, forbidden: str
) -> None:
    item = registered(text)
    assert expected in item.text
    assert forbidden not in item.text


@pytest.mark.parametrize(
    ("acronym", "expected"),
    [
        ("OS", "overall survival"),
        ("BP", "blood pressure"),
        ("CAP", "community acquired pneumonia"),
        ("ART", "antiretroviral therapy"),
        ("AE", "adverse event"),
        ("MI", "myocardial infarction"),
    ],
)
def test_uppercase_short_acronyms_expand(acronym: str, expected: str) -> None:
    assert expected in registered(f"incidence of {acronym}").text


def test_generic_registered_measure_falls_back_to_description() -> None:
    outcome = RegisteredOutcome(
        id="P1",
        role="primary",
        measure="Composite Safety Endpoint",
        description=(
            "Composite of cardiac death, myocardial infarction and "
            "definite/probable stent thrombosis at one year"
        ),
        time_frame="one year",
    )
    item = canonicalize_registered(outcome)[0]
    assert "composite safety endpoint" not in item.text
    assert "stent thrombosis" in item.text
    assert "myocardial infarction" in item.text
    assert item.is_composite


def test_specific_registered_measure_still_ignores_description() -> None:
    outcome = RegisteredOutcome(
        id="P1",
        role="primary",
        measure="Overall Survival",
        description="a statistical analysis plan that is not the measure",
        time_frame="2 years",
    )
    item = canonicalize_registered(outcome)[0]
    assert item.text == "overall survival"


def test_generic_measure_without_description_is_kept() -> None:
    item = registered("Primary Efficacy Endpoint")
    assert "primary efficacy endpoint" in item.text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Modified Rankin Scale (MRS) score", "modified rankin scale"),
        ("mRS score at day 90", "modified rankin scale"),
        ("daily accelerometer units", "daily accelerometry units"),
        ("reduction in LDL-C level", "reduction in ldl cholesterol level"),
        ("objective response rate", "response rate"),
        ("quality of life (FKSI-DRS)", "fksi drs"),
    ],
)
def test_reported_outcome_synonyms_canonicalize(raw: str, expected: str) -> None:
    item = reported(raw)
    assert expected in item.text


@pytest.mark.parametrize(
    "raw",
    [
        "Relative risk reduction in cardiovascular mortality",
        "Absolute risk reduction in all-cause mortality",
    ],
)
def test_risk_reduction_stays_binary(raw: str) -> None:
    assert metric_class(raw) is MetricClass.BINARY


def test_inline_acronym_definition_expands_the_registered_measure() -> None:
    # NCT01372748 S1: the registry defines MRS in the description while the
    # measure and the paper only ever say the acronym / "modified Rankin scale".
    item = canonicalize_registered(
        RegisteredOutcome(
            id="S1",
            role="secondary",
            measure="Percentage of Participants Scoring at or Below a 3 on the MRS Scale",
            description=(
                "Neurologic status at discharge will be assessed using the "
                "modified Rankin Score (MRS). A higher value indicates a worse outcome."
            ),
            time_frame="until discharge",
        )
    )[0]
    assert "modified rankin score scale" in item.text
    assert "mrs" not in item.tokens


def test_inline_acronym_definition_collects_small_words() -> None:
    assert _inline_acronym_definitions("Duration of hospital stay (DHS)") == {
        "DHS": "Duration of hospital stay"
    }
    assert _inline_acronym_definitions(
        "FACT score",
        "Health-related quality of life was measured with the Functional Assessment of Cancer Therapy (FACT)",
    ) == {"FACT": "Functional Assessment of Cancer Therapy"}


def test_inline_acronym_definition_ignores_non_acronym_parentheticals() -> None:
    assert (
        _inline_acronym_definitions(
            "response rate",
            "measured in 120 patients (n=120) at week 12 (95% CI) for the primary endpoint (primary)",
        )
        == {}
    )


def test_inline_acronym_without_a_long_form_is_not_expanded() -> None:
    outcome = RegisteredOutcome(
        id="S1",
        role="secondary",
        measure="XYZ score at week 12",
        description="the quick brown fox jumps over (XYZ)",
    )
    item = canonicalize_registered(outcome)[0]
    assert "xyz" in item.tokens
    assert "quick" not in item.tokens


def test_inline_acronym_definitions_do_not_leak_across_outcomes() -> None:
    defined = canonicalize_registered(
        RegisteredOutcome(
            id="S1",
            role="secondary",
            measure="MRS score",
            description="neurologic status using the modified Rankin Score (MRS)",
        )
    )[0]
    bare = canonicalize_registered(
        RegisteredOutcome(id="S2", role="secondary", measure="MRS score")
    )[0]
    assert "modified rankin score" in defined.text
    assert "modified" not in bare.tokens


@pytest.mark.parametrize(
    ("measure", "description", "reported_text", "rule"),
    [
        (
            "Survival (PFS)",
            "Measured as progression-free survival (PFS) at 12 months.",
            "Overall survival",
            "overall_vs_progression_free_survival",
        ),
        (
            "Blood pressure (SBP)",
            "Systolic blood pressure (SBP) was measured at baseline.",
            "Diastolic blood pressure",
            "systolic_vs_diastolic",
        ),
        (
            "Cholesterol (LDL)",
            "Low-density lipoprotein (LDL) cholesterol was measured.",
            "HDL cholesterol",
            "ldl_vs_hdl_cholesterol",
        ),
        (
            "Glucose (FPG)",
            "Fasting plasma glucose (FPG) was measured.",
            "Postprandial glucose",
            "fasting_vs_postprandial_glucose",
        ),
    ],
)
def test_parenthetical_acronym_use_in_measure_keeps_conflict_veto(
    measure: str, description: str, reported_text: str, rule: str
) -> None:
    # The acronym is defined in the description; "(ACR)" in the measure is a
    # use, not a definition site, so the qualifier must survive expansion.
    reg = canonicalize_registered(
        RegisteredOutcome(
            id="P1",
            role="primary",
            measure=measure,
            description=description,
            time_frame="12 months",
        )
    )[0]
    rep = reported(reported_text)
    assert conflict(reg, rep) == rule
    assert conflict(rep, reg) == rule


def test_parenthetical_acronym_use_in_reported_quote_keeps_conflict_veto() -> None:
    reg = registered("Overall survival")
    rep = reported(
        "Survival (PFS)",
        quote="Progression-free survival (PFS) was 8.2 months vs 6.1 months.",
    )
    assert conflict(reg, rep) == "overall_vs_progression_free_survival"
    assert conflict(rep, reg) == "overall_vs_progression_free_survival"


@pytest.mark.parametrize(
    "text",
    [
        "Assessed at the end of the study (OS)",
        "Assessed at endpoint (AE)",
        "Measured by protocol (BP)",
        "Analyzed in the trial (ITT)",
        "Incidence of cancer in (CI)",
        "Participants with high odds (WHO)",
    ],
)
def test_inline_acronym_long_form_cannot_edge_on_small_words(text: str) -> None:
    assert _inline_acronym_definitions(text) == {}


@pytest.mark.parametrize(
    "text",
    [
        "In patients with diabetes, insulin (DI)",
        "Secondary: overall survival (SOS)",
        "Systolic blood pressure. (SBP)",
    ],
)
def test_inline_acronym_long_form_cannot_cross_clause_punctuation(text: str) -> None:
    assert _inline_acronym_definitions(text) == {}


def test_hba1c_parenthetical_still_canonicalizes() -> None:
    item = canonicalize_registered(
        RegisteredOutcome(
            id="P1",
            role="primary",
            measure="HbA1c",
            description="Change in glycated hemoglobin (HbA1c) from baseline",
        )
    )[0]
    assert "glycated" in item.tokens


def _registered_with(measure: str, description: str) -> CanonicalOutcome:
    return canonicalize_registered(
        RegisteredOutcome(id="P1", role="primary", measure=measure, description=description, time_frame="12 months")
    )[0]


@pytest.mark.parametrize(
    ("measure", "description"),
    [
        ("LDL cholesterol", "Low-density lipoprotein (LDL) cholesterol at 12 months."),
        ("HDL cholesterol", "High-density lipoprotein (HDL) cholesterol at 12 months."),
    ],
)
def test_curated_acronym_keeps_its_cholesterol_veto(measure: str, description: str) -> None:
    reg = _registered_with(measure, description)
    assert conflict(reg, reported("Total cholesterol")) == "total_vs_ldl_hdl_cholesterol"


def test_hyphenated_curated_acronym_still_matches_itself() -> None:
    reg = _registered_with("Change in LDL-C", "Low-density lipoprotein (LDL) cholesterol change from baseline.")
    for text in ("Change in LDL-C", "Change in LDL cholesterol"):
        assert reg.text == reported(text).text, text


def test_long_form_containing_its_own_acronym_is_not_expanded() -> None:
    reg = _registered_with("HIV Infection Value (HIV)", "")
    assert "infection value infection value" not in reg.text


def test_registry_acronym_definitions_expand_bare_reported_measures() -> None:
    outcomes = (
        RegisteredOutcome(
            id="S1",
            role="secondary",
            measure="ovarian hyper stimulation syndrome (OHSS) rate",
            description="Total number of cases with symptoms of ovarian hyper-stimulation syndrome.",
        ),
        RegisteredOutcome(
            id="S2",
            role="secondary",
            measure="Quality of retrieved oocytes",
            description="Assessed via embryo morphology score (EMS) at day 3.",
        ),
    )
    trial_defs = registry_acronym_definitions(outcomes)
    assert trial_defs == {
        "OHSS": "ovarian hyper stimulation syndrome",
        "EMS": "embryo morphology score",
    }
    reg = canonicalize_registered(outcomes[0], acronym_definitions=trial_defs)[0]
    rep = canonicalize_reported(
        AlignedOutcome(
            outcome=ExtractedOutcome(
                measure="OHSS rate",
                metric="rate",
                reported_role="secondary",
                quote="OHSS rate was lower in the minimal group.",
                section="results",
            ),
            quote_score=100,
        ),
        0,
        acronym_definitions=trial_defs,
    )
    assert rep.text == reg.text
    assert "ohss" not in rep.tokens


def test_registry_acronyms_do_not_override_curated_synonyms_or_split_hyphens() -> None:
    outcomes = (
        RegisteredOutcome(
            id="P1",
            role="primary",
            measure="Lower Dose Level (LDL) at 12 weeks",
            description="Progression-free survival (PFS) and ovarian stimulation (OS).",
        ),
    )
    trial_defs = registry_acronym_definitions(outcomes)
    assert trial_defs == {}

    poisoned = {"LDL": "Lower Dose Level", "PFS": "Pediatric Functional Score", "OS": "Ovarian Stimulation"}
    ldl_rep = canonicalize_reported(
        AlignedOutcome(
            outcome=ExtractedOutcome(measure="LDL", quote="LDL", section="results"),
            quote_score=100,
        ),
        0,
        acronym_definitions=poisoned,
    )
    assert ldl_rep.text == "ldl cholesterol"
    assert conflict(ldl_rep, reported("Total cholesterol")) == "total_vs_ldl_hdl_cholesterol"

    ldlc_rep = canonicalize_reported(
        AlignedOutcome(
            outcome=ExtractedOutcome(measure="Change in LDL-C", quote="Change in LDL-C", section="results"),
            quote_score=100,
        ),
        1,
        acronym_definitions=poisoned,
    )
    assert ldlc_rep.text == "change in ldl cholesterol"

    pfs_rep = canonicalize_reported(
        AlignedOutcome(
            outcome=ExtractedOutcome(measure="PFS", quote="PFS", section="results"),
            quote_score=100,
        ),
        2,
        acronym_definitions=poisoned,
    )
    assert pfs_rep.text == "progression free survival"
    assert conflict(pfs_rep, registered("Overall survival")) == "overall_vs_progression_free_survival"

    os_rep = canonicalize_reported(
        AlignedOutcome(
            outcome=ExtractedOutcome(measure="OS", quote="OS", section="results"),
            quote_score=100,
        ),
        3,
        acronym_definitions=poisoned,
    )
    assert os_rep.text == "overall survival"


def test_reported_own_acronym_definition_overrides_registry_definition() -> None:
    outcomes = (
        RegisteredOutcome(
            id="S1",
            role="secondary",
            measure="ovarian hyper stimulation syndrome (OHSS) rate",
        ),
    )
    trial_defs = registry_acronym_definitions(outcomes)

    rep_in_quote = canonicalize_reported(
        AlignedOutcome(
            outcome=ExtractedOutcome(
                measure="OHSS rate",
                quote="Oral Health Satisfaction Survey (OHSS) rate was 92%.",
                section="results",
            ),
            quote_score=100,
        ),
        0,
        acronym_definitions=trial_defs,
    )
    assert rep_in_quote.text == "oral health satisfaction survey rate"

    rep_in_measure = canonicalize_reported(
        AlignedOutcome(
            outcome=ExtractedOutcome(
                measure="Oral Health Satisfaction Survey (OHSS) rate",
                quote="Oral Health Satisfaction Survey (OHSS) rate was 92%.",
                section="results",
            ),
            quote_score=100,
        ),
        1,
        acronym_definitions=trial_defs,
    )
    assert rep_in_measure.text == "oral health satisfaction survey rate"


def test_registry_acronym_in_reported_parenthetical_use_expands_without_deleting_qualifier() -> None:
    outcomes = (
        RegisteredOutcome(
            id="S1",
            role="secondary",
            measure="ovarian hyper stimulation syndrome (OHSS) rate",
        ),
    )
    trial_defs = registry_acronym_definitions(outcomes)
    rep = canonicalize_reported(
        AlignedOutcome(
            outcome=ExtractedOutcome(
                measure="Adverse event (OHSS)",
                quote="Adverse event (OHSS) occurred in 3 patients.",
                section="results",
            ),
            quote_score=100,
        ),
        0,
        acronym_definitions=trial_defs,
    )
    assert "ovarian hyper stimulation syndrome" in rep.text
    assert "adverse event" in rep.text


def test_registry_acronym_defined_differently_in_a_description_is_dropped() -> None:
    outcomes = (
        RegisteredOutcome(
            id="P1",
            role="primary",
            measure="Primary outcome",
            description="Patients completed a clinical rating (CR) questionnaire.",
        ),
        RegisteredOutcome(
            id="S1",
            role="secondary",
            measure="Complete remission (CR) rate",
        ),
    )
    trial_defs = registry_acronym_definitions(outcomes)
    assert "CR" not in trial_defs


def test_registry_acronym_definitions_drop_conflicting_long_forms() -> None:
    outcomes = (
        RegisteredOutcome(id="P1", role="primary", measure="All Cause Mortality (ACM) at 12 months"),
        RegisteredOutcome(id="S1", role="secondary", measure="Acute Cardiac Monitoring (ACM) duration"),
    )
    trial_defs = registry_acronym_definitions(outcomes)
    assert "ACM" not in trial_defs


def test_registry_acronym_conflict_survives_a_repeated_definition() -> None:
    outcomes = (
        RegisteredOutcome(
            id="P1",
            role="primary",
            measure="All Cause Mortality (ACM)",
            description="Death from any cause, All Cause Mortality (ACM), at 12 months.",
        ),
        RegisteredOutcome(id="S1", role="secondary", measure="Acute Cardiac Monitoring (ACM)"),
    )
    assert "ACM" not in registry_acronym_definitions(outcomes)


def test_registry_acronym_conflict_between_measure_and_description_is_dropped() -> None:
    outcomes = (
        RegisteredOutcome(id="P1", role="primary", measure="All Cause Mortality (ACM)"),
        RegisteredOutcome(
            id="S1",
            role="secondary",
            measure="Secondary outcome",
            description="Hours of Acute Cardiac Monitoring (ACM) per patient.",
        ),
    )
    assert "ACM" not in registry_acronym_definitions(outcomes)
