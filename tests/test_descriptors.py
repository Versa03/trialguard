"""Baseline descriptors registered as outcomes: not MISSING when the paper's baseline table reports them."""

import numpy as np
import pytest

from trialguard import canon, descriptors, pipeline, verdict
from trialguard.models import (
    AlignedOutcome, Category, ExtractedOutcome, Paper, PaperSection, RegisteredOutcome, RegistryRecord, ResolvedIds, Usage,
)

TIME_FRAME = "through study completion, an average of 4 months"


def sec(measure, time_frame="", role="secondary", sid="S1"):
    return RegisteredOutcome(id=sid, role=role, measure=measure, time_frame=time_frame)


def paper(*tables, source="oa_xml", sections=()):
    return Paper(source=source, text="\n\n".join(tables), sections=tuple(sections), tables=tuple(tables))


BASELINE_TABLE = (
    "Table 1 Demographic and anthropometric data at baseline\n\n"
    "| Variable | Mean (SD) |\n| Age (years) | 31.4 (5.1) |\n| Body weight (kg) | 70.2 (9.6) |\n| Height (cm) | 171.3 (8.8) |"
)
# The caption does not say "baseline": a descriptive table counts only when its rows are participant characteristics.
DESCRIPTIVE_TABLE = (
    "Table 1 Descriptive statistics of the collected variables\n\n"
    "| Variable | Value |\n| Age (years) | 31.4 |\n| Weight (kg) | 70.2 |"
)
RESULTS_TABLE = "Table 4 Time in the test by group\n\n| Group | Time |\n| Age | 1 |\n| A | 12.0 |"


@pytest.mark.parametrize(
    "measure, time_frame",
    [
        ("Age", TIME_FRAME),
        ("Sex", ""),
        ("Height.", TIME_FRAME),
        ("Weight.", "Baseline"),
        ("Body mass index", "baseline"),
        ("Gender", "at enrollment"),
        ("Serum ferritin", "Baseline"),
        ("Hemoglobin at baseline", "Day 0"),
        ("Blood pressure", "At screening"),
        ("Date of birth", "From baseline through study completion"),
    ],
)
def test_descriptors_are_recognised(measure, time_frame):
    assert descriptors.is_baseline_descriptor(sec(measure, time_frame))


@pytest.mark.parametrize(
    "measure, time_frame",
    [
        ("Weight", "Baseline and week 12"),
        ("Body weight", "12 weeks"),
        ("Change in body weight", TIME_FRAME),
        ("Weight loss", "baseline"),
        ("Mean change from baseline in HbA1c", "Baseline"),
        ("Systolic blood pressure", "12 weeks"),
        ("Overall survival", TIME_FRAME),
        ("Time-trials (Experimental Group)", TIME_FRAME),
        # A later timepoint hidden after a comma or semicolon, behind an "average of" span.
        ("Systolic blood pressure", "From baseline, an average of 4 months, and at week 12, week 24"),
        ("Weight", "Baseline; mean of 3 measurements at week 12"),
        # Standard longitudinal CT.gov time frames are not baseline-only.
        ("HbA1c", "From baseline through study completion"),
        ("Systolic blood pressure", "From randomization through study completion, an average of 12 months"),
        ("HbA1c", "Baseline to endpoint"),
        ("HbA1c", "Baseline and termination"),
        ("Weight", "From baseline through study completion"),
        # Weight and BMI change during a trial: the trial-wide duration boilerplate does not make them baseline-only.
        ("Weight.", TIME_FRAME),
        ("Body mass index", TIME_FRAME),
        ("Weight", ""),
        ("HbA1c", "Baseline until discharge"),
        ("HbA1c", "Baseline and follow-up"),
        ("Hemoglobin", "Baseline over 6 months"),
        ("Hemoglobin", "At baseline and at the end of the trial"),
        # A bracketed qualifier is part of the measure.
        ("Body weight (change from baseline)", TIME_FRAME),
        ("Body weight (change from baseline)", "Baseline"),
        ("Weight (loss)", TIME_FRAME),
        ("Weight (at week 12)", TIME_FRAME),
        ("Serum ferritin (change)", "Baseline"),
        # Birth weight is something that happens to a newborn, not a participant characteristic.
        ("Birth weight", "at delivery"),
        ("Birth weight", ""),
    ],
)
def test_real_endpoints_are_not_descriptors(measure, time_frame):
    assert not descriptors.is_baseline_descriptor(sec(measure, time_frame))


def test_a_primary_outcome_is_never_a_descriptor():
    assert not descriptors.is_baseline_descriptor(sec("Age", TIME_FRAME, role="primary", sid="P1"))


def test_descriptor_is_reported_when_it_is_a_row_of_a_baseline_table():
    outcomes = [sec("Age", TIME_FRAME, sid="S1"), sec("Weight.", "Baseline", sid="S2"), sec("Height (cm)", sid="S3")]
    assert descriptors.reported_as_baseline(outcomes, paper(BASELINE_TABLE)) == {"S1", "S2", "S3"}


def test_weight_under_the_study_duration_boilerplate_stays_missing_despite_a_baseline_row():
    assert descriptors.reported_as_baseline([sec("Weight.", TIME_FRAME)], paper(BASELINE_TABLE)) == set()


@pytest.mark.parametrize(
    "caption, header",
    [
        ("Table 2 Characteristics of participants at 1 year", "| Variable | Mean (SD) |"),
        ("Table 1 Baseline characteristics", "| Variable | Baseline | Day 28 |"),
        ("Table 1 Baseline characteristics", "| Variable | Baseline | Year 1 |"),
    ],
)
def test_a_table_with_a_later_day_or_year_is_not_baseline_evidence(caption, header):
    table = f"{caption}\n\n{header}\n| Age (years) | 31.4 |"
    assert descriptors.reported_as_baseline([sec("Age")], paper(table)) == set()


def test_the_header_row_is_not_a_row_label():
    table = "Table 1 Baseline characteristics\n\n| Age | Group A | Group B |\n| Sex, female | 12 | 11 |"
    assert descriptors.reported_as_baseline([sec("Age")], paper(table)) == set()


def test_a_descriptive_caption_without_the_word_baseline_counts_when_its_rows_are_characteristics():
    outcomes = [sec("Age", sid="S1"), sec("Weight", "Baseline", sid="S2")]
    assert descriptors.reported_as_baseline(outcomes, paper(DESCRIPTIVE_TABLE)) == {"S1", "S2"}


def test_a_descriptive_caption_with_a_single_characteristic_row_is_not_enough():
    table = "Table 1 Descriptive statistics of the collected variables\n\n| Variable | Value |\n| Age | 31.4 |\n| Time | 9 |"
    assert descriptors.reported_as_baseline([sec("Age")], paper(table)) == set()


def test_no_evidence_in_the_paper_keeps_the_outcome_missing():
    outcomes = [sec("Age", TIME_FRAME), sec("Sex", TIME_FRAME, sid="S2")]
    assert descriptors.reported_as_baseline(outcomes, paper(BASELINE_TABLE.replace("Age", "Years old"))) == set()
    assert descriptors.reported_as_baseline(outcomes, paper()) == set()


def test_a_row_in_a_results_table_is_not_baseline_evidence():
    assert descriptors.reported_as_baseline([sec("Age")], paper(RESULTS_TABLE)) == set()


@pytest.mark.parametrize(
    "caption",
    [
        "Table 2 Results for the participants",
        "Table 3 Characteristics of patients with adverse events",
        "Table 3 Adverse events in the study population",
        "Table 4 Multivariable regression model in the sample",
        "Table 4 Subjects in the descriptive analysis: odds ratios",
        "Table 5 Change from baseline by group",
        "Table 5 Baseline-adjusted differences between groups",
        "Table 6 Participants and outcomes at 12 weeks",
        "Table 7 Subjects",
        "Table 8 Descriptive results",
    ],
)
def test_other_kinds_of_table_are_not_baseline_evidence_even_with_a_matching_row(caption):
    table = f"{caption}\n\n| Variable | Estimate |\n| Age | 0.4 |\n| Sex | 1.2 |\n| Weight | 0.9 |"
    assert descriptors.reported_as_baseline([sec("Age"), sec("Weight", sid="S2")], paper(table)) == set()


def test_a_baseline_table_with_follow_up_columns_is_not_baseline_evidence():
    table = "Table 2 Characteristics at baseline\n\n| Variable | Baseline | Week 12 |\n| Weight | 70.2 | 68.0 |"
    assert descriptors.reported_as_baseline([sec("Weight", TIME_FRAME)], paper(table)) == set()


def test_the_variable_must_be_a_row_label_not_a_column_header_or_a_cell():
    table = (
        "Table 1 Baseline characteristics\n\n| Variable | Age | Sex |\n| Group A | 30 | M |\n| Group B | Age | F |"
    )
    assert descriptors.reported_as_baseline([sec("Age"), sec("Sex", sid="S2")], paper(table)) == set()


def test_a_longer_row_label_is_a_different_variable():
    table = "Table 1 Baseline characteristics\n\n| Variable | Value |\n| Weight loss (kg) | 3 |"
    assert descriptors.reported_as_baseline([sec("Weight", TIME_FRAME)], paper(table)) == set()


def test_abstract_only_never_excuses_an_outcome():
    assert descriptors.reported_as_baseline([sec("Age")], paper(BASELINE_TABLE, source="abstract_only")) == set()


def test_a_baseline_section_counts_as_evidence():
    section = PaperSection(name="results", text="Baseline characteristics.\n\nThe mean age was 31.4 years.")
    assert descriptors.reported_as_baseline([sec("Age")], paper(sections=[section])) == {"S1"}


@pytest.mark.parametrize(
    "text",
    [
        "Results.\n\nBaseline characteristics were similar. The mean age of dropouts was 40 years.",
        "Baseline characteristics.\n\nThe participants were young.",
        "Baseline characteristics.\n\nAge loss was 3 years.",
        "Baseline characteristics.\n\nThe mean age rose by 2 years at week 12.",
        "Outcomes.\n\nThe mean age was 31.4 years.",
    ],
)
def test_prose_without_a_baseline_statement_of_the_value_is_not_evidence(text):
    assert descriptors.reported_as_baseline([sec("Age")], paper(sections=[PaperSection(name="results", text=text)])) == set()


class ConceptEmbedder:
    def embed(self, texts):
        concepts = sorted({t.split()[0] for t in texts})
        return np.array([[1.0 if t.split()[0] == c else 0.0 for c in concepts] for t in texts])


def canonical(outcomes):
    return [c for o in outcomes for c in canon.canonicalize_registered(o)]


def test_verdict_marks_an_unmatched_descriptor_with_evidence_as_baseline_characteristic():
    outcomes = [sec("Age", TIME_FRAME, sid="S1"), sec("Sex", TIME_FRAME, sid="S2")]
    decisions = verdict.decide(canonical(outcomes), [], ConceptEmbedder(), baseline_reported=frozenset({"S1"}))
    got = {d.registered_id: d for d in decisions}
    assert got["S1"].category is Category.BASELINE_CHARACTERISTIC and not got["S1"].major
    assert got["S2"].category is Category.MISSING_SECONDARY
    assert not verdict.is_discrepant(decisions)


def test_a_primary_is_never_excused_even_when_a_caller_passes_its_id():
    decisions = verdict.decide(
        canonical([sec("Age", TIME_FRAME, role="primary", sid="P1")]), [], ConceptEmbedder(),
        baseline_reported=frozenset({"P1"}),
    )
    assert [d.category for d in decisions] == [Category.MISSING_PRIMARY]
    assert verdict.is_discrepant(decisions)


def test_a_matched_descriptor_keeps_its_normal_verdict():
    reported = [canon.canonicalize_reported(
        AlignedOutcome(outcome=ExtractedOutcome(measure="Age", quote="q", section="results"), quote_score=100), 0)]
    decisions = verdict.decide(canonical([sec("Age")]), reported, ConceptEmbedder(), baseline_reported=frozenset({"S1"}))
    assert [d.category for d in decisions] == [Category.MATCHED_EXACT]


class WordEmbedder:
    def embed(self, texts):
        vocab = sorted({w for t in texts for w in t.split()})
        rows = np.array([[1.0 if w in t.split() else 0.0 for w in vocab] for t in texts])
        return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)


def audit_with(monkeypatch, paper_obj, outcomes):
    monkeypatch.setenv("TRIALGUARD_EXTRACT_SAMPLES", "1")
    registry = RegistryRecord(nct_id="NCT00000001", title="t", outcomes=tuple(outcomes))
    monkeypatch.setattr(pipeline, "resolve", lambda identifier, client: ResolvedIds(nct_id="NCT00000001"))
    monkeypatch.setattr(pipeline, "fetch_registry", lambda nct, client, date: registry)
    monkeypatch.setattr(pipeline, "load_paper", lambda ids, client, pdf: paper_obj)
    monkeypatch.setattr(pipeline, "extract", lambda p, llm: ((), Usage()))
    return pipeline.audit("NCT00000001", client=None, llm=None, embedder=WordEmbedder())


def test_audit_reports_a_baseline_descriptor_as_such_and_flags_a_real_missing_outcome(monkeypatch):
    outcomes = [
        sec("Age", TIME_FRAME, sid="S1"),
        sec("Body weight", "Baseline and week 12", sid="S2"),
        sec("Sex", TIME_FRAME, sid="S3"),
    ]
    result = audit_with(monkeypatch, paper(BASELINE_TABLE), outcomes)
    assert {d.registered_id: d.category for d in result.decisions} == {
        "S1": Category.BASELINE_CHARACTERISTIC,
        "S2": Category.MISSING_SECONDARY,
        "S3": Category.MISSING_SECONDARY,
    }
    assert not result.discrepant
