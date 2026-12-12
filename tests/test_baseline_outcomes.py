"""Baseline descriptors filed as registered outcomes, and the time-trial/time-test match.

Synthetic paper snippets only; no paper text is committed.
"""

import os

import numpy as np
import pytest

from trialguard import canon, verdict
from trialguard.models import (
    AlignedOutcome,
    Category,
    ExtractedOutcome,
    Paper,
    PaperSection,
    RegisteredOutcome,
)

needs_model = pytest.mark.skipif(not os.environ.get("TRIALGUARD_EMBED_TESTS"), reason="loads the ONNX model")


class ExactTextEmbedder:
    def embed(self, texts):
        vocab = sorted(set(texts))
        return np.array([[1.0 if t == v else 0.0 for v in vocab] for t in texts])


def registered(measure, role="secondary", time_frame="", sid=None):
    return RegisteredOutcome(
        id=sid or ("P1" if role == "primary" else "S1"),
        role=role,
        measure=measure,
        time_frame=time_frame,
    )


def paper(*sections: tuple[str, str]) -> Paper:
    return Paper(
        source="oa_xml",
        text="\n".join(text for _, text in sections),
        sections=tuple(PaperSection(name=name, text=text) for name, text in sections),
    )


BASELINE_PAPER = paper(
    ("results", "Table 1 shows the baseline characteristics of the participants. "
                "The experimental and sham groups were comparable at baseline."),
    ("table", "Table 1 Descriptive baseline data of the participants\n"
              "Variable | Experimental group | Sham group\n"
              "Age (years) | 24.5 | 23.8\n"
              "Sex | 6 men, 4 women | 5 men, 5 women\n"
              "Weight (kg) | 68.1 | 70.2\n"
              "Height (cm) | 172 | 171\n"
              "Daily training (hours) | 12.0 | 11.5\n"
              "Better style | Breaststroke 6, Crawl 4 | Breaststroke 5, Crawl 5\n"
              "Personal best record (s) | 27.4 | 28.1"),
)

OUTCOME_PAPER = paper(
    ("results", "The primary outcome was the change in swimming time. "
                "Secondary outcomes were analysed by group."),
)


def reported(measure, index=0, role="primary"):
    outcome = ExtractedOutcome(measure=measure, reported_role=role, quote="q", section="results")
    return canon.canonicalize_reported(AlignedOutcome(outcome=outcome, quote_score=100), index)


def audit(outcomes, paper_, reported_measures=()):
    regs = [c for o in outcomes for c in canon.canonicalize_registered(o)]
    reps = [reported(m, i, "primary") for i, m in enumerate(reported_measures)]
    return verdict.decide(
        regs, reps, ExactTextEmbedder(),
        baseline_ids=verdict.baseline_reported_ids(outcomes, paper_),
    )


@pytest.mark.parametrize(
    "measure",
    ["Age", "Sex", "Weight", "Height", "Daily training time", "Best swimming stroke", "Personal mark 50 mts."],
)
def test_baseline_descriptor_reported_in_baseline_table_is_not_missing(measure):
    decisions = audit([registered(measure)], BASELINE_PAPER)
    assert [(d.registered_id, d.category, d.major) for d in decisions] == [
        ("S1", Category.BASELINE_CHARACTERISTIC, False)
    ]
    assert not verdict.is_discrepant(decisions)


def test_baseline_descriptor_without_baseline_evidence_stays_missing():
    # The registry descriptor exists, but the paper never reports baseline data.
    decisions = audit([registered("Age")], OUTCOME_PAPER)
    assert [(d.registered_id, d.category) for d in decisions] == [("S1", Category.MISSING_SECONDARY)]


def test_descriptor_mentioned_only_outside_baseline_context_stays_missing():
    # "weight" appears in the results narrative but not in any baseline section/table.
    paper_ = paper(
        ("results", "Weight change was not different between groups at week 12."),
    )
    decisions = audit([registered("Weight")], paper_)
    assert [(d.registered_id, d.category) for d in decisions] == [("S1", Category.MISSING_SECONDARY)]


def test_unreported_baseline_descriptor_stays_missing():
    # Age is a descriptor, but this paper's baseline table has no age row.
    paper_ = paper(
        ("results", "Baseline characteristics are shown in Table 1."),
        ("table", "Table 1 Baseline characteristics\nVariable | Group\nWeight (kg) | 68.1"),
    )
    decisions = audit([registered("Age")], paper_)
    assert [(d.registered_id, d.category) for d in decisions] == [("S1", Category.MISSING_SECONDARY)]


def test_change_measure_is_never_a_baseline_descriptor():
    decisions = audit([registered("Change in body weight")], BASELINE_PAPER)
    assert [(d.registered_id, d.category) for d in decisions] == [("S1", Category.MISSING_SECONDARY)]


def test_baseline_only_timeframe_descriptor_reported_as_baseline():
    # A non-vocabulary measure measured only at baseline still counts as a descriptor
    # when the paper's baseline data reports it.
    paper_ = paper(
        ("results", "Baseline characteristics are shown in Table 1."),
        ("table", "Table 1 Baseline characteristics\nSix minute walk distance (m) | 480"),
    )
    decisions = audit([registered("Six minute walk distance", time_frame="Baseline")], paper_)
    assert [(d.registered_id, d.category) for d in decisions] == [
        ("S1", Category.BASELINE_CHARACTERISTIC)
    ]


def test_baseline_timeframe_with_later_timepoints_is_not_a_descriptor():
    # "Baseline and week 12" means the outcome is also measured after baseline, so it
    # is a real endpoint: absent from the paper it must stay MISSING.
    decisions = audit(
        [registered("Six minute walk distance", time_frame="Baseline and week 12")],
        BASELINE_PAPER,
    )
    assert [(d.registered_id, d.category) for d in decisions] == [("S1", Category.MISSING_SECONDARY)]


def test_time_trials_match_same_measure_reported_as_time_trial():
    # "(Experimental Group)" is an arm label, not part of the measure; "time trial"
    # and "time test" are the same kind of measurement.
    regs = [c for c in canon.canonicalize_registered(registered("Time-trials (Experimental Group)", role="primary"))]
    reps = [reported("time-trials")]
    decisions = verdict.decide(regs, reps, ExactTextEmbedder())
    assert [(d.registered_id, d.reported_index, d.category) for d in decisions] == [
        ("P1", 0, Category.MATCHED_EXACT)
    ]


@pytest.fixture(scope="module")
def embedder():
    from trialguard.embed import FastEmbedder

    return FastEmbedder()


@needs_model
def test_time_trials_match_descriptive_report(embedder):
    # The registry says "time-trials"; the paper reports the swimming-test phrasing.
    regs = [c for c in canon.canonicalize_registered(registered("Time-trials (Experimental Group)", role="primary"))]
    reps = [reported("time obtained in 50 m test")]
    assert verdict.matchable(verdict.score_matrix(regs, reps, embedder)[0][0])
