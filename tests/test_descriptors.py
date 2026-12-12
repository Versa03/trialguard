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
    "Table 1 Baseline characteristics of the participants\n\n"
    "| Variable | Mean (SD) |\n| Age (years) | 22.7 (2.3) |\n| Body weight (kg) | 58.1 (8.9) |\n| Height (cm) | 168.5 (11.8) |"
)
# The caption does not say "baseline": a descriptive table is evidence too.
DESCRIPTIVE_TABLE = "Table 1 Descriptive measures of the variables collected\n\n| Variable | Value |\n| Age (years) | 22.7 |"
RESULTS_TABLE = "Table 4 Time obtained in the 50 m test by group\n\n| Group | Time |\n| Age | 1 |\n| A | 35.1 |"


@pytest.mark.parametrize(
    "measure, time_frame",
    [
        ("Age", TIME_FRAME),
        ("Sex", ""),
        ("Height.", TIME_FRAME),
        ("Weight.", TIME_FRAME),
        ("Body mass index", "baseline"),
        ("Gender", "at enrollment"),
        ("Serum ferritin", "Baseline"),
        ("Hemoglobin at baseline", "Day 0"),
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
    ],
)
def test_real_endpoints_are_not_descriptors(measure, time_frame):
    assert not descriptors.is_baseline_descriptor(sec(measure, time_frame))


def test_a_primary_outcome_is_never_a_descriptor():
    assert not descriptors.is_baseline_descriptor(sec("Age", TIME_FRAME, role="primary", sid="P1"))


def test_descriptor_is_reported_when_it_is_a_row_of_a_baseline_table():
    outcomes = [sec("Age", TIME_FRAME, sid="S1"), sec("Weight.", TIME_FRAME, sid="S2"), sec("Height (cm)", sid="S3")]
    assert descriptors.reported_as_baseline(outcomes, paper(BASELINE_TABLE)) == {"S1", "S2", "S3"}


def test_a_descriptive_caption_without_the_word_baseline_counts():
    assert descriptors.reported_as_baseline([sec("Age")], paper(DESCRIPTIVE_TABLE)) == {"S1"}


def test_no_evidence_in_the_paper_keeps_the_outcome_missing():
    outcomes = [sec("Age", TIME_FRAME), sec("Sex", TIME_FRAME, sid="S2")]
    assert descriptors.reported_as_baseline(outcomes, paper(BASELINE_TABLE.replace("Age", "Years old"))) == set()
    assert descriptors.reported_as_baseline(outcomes, paper()) == set()


def test_a_row_in_a_results_table_is_not_baseline_evidence():
    assert descriptors.reported_as_baseline([sec("Age")], paper(RESULTS_TABLE)) == set()


def test_a_longer_row_label_is_a_different_variable():
    table = "Table 1 Baseline characteristics\n\n| Variable | Value |\n| Weight loss (kg) | 3 |"
    assert descriptors.reported_as_baseline([sec("Weight", TIME_FRAME)], paper(table)) == set()


def test_abstract_only_never_excuses_an_outcome():
    assert descriptors.reported_as_baseline([sec("Age")], paper(BASELINE_TABLE, source="abstract_only")) == set()


def test_a_baseline_section_counts_as_evidence():
    section = PaperSection(name="results", text="Baseline characteristics. The mean age was 22.7 years.")
    other = PaperSection(name="results", text="Results. The mean age of dropouts was higher.")
    assert descriptors.reported_as_baseline([sec("Age")], paper(sections=[section])) == {"S1"}
    assert descriptors.reported_as_baseline([sec("Age")], paper(sections=[other])) == set()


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
