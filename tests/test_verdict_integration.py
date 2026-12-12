import os

import pytest

from trialguard import canon, verdict
from trialguard.models import AlignedOutcome, Category, ExtractedOutcome, RegisteredOutcome

needs_model = pytest.mark.skipif(not os.environ.get("TRIALGUARD_EMBED_TESTS"), reason="loads the ONNX model")


def registered(measure, role="primary", time_frame=""):
    return list(canon.canonicalize_registered(RegisteredOutcome(id="P1", role=role, measure=measure, time_frame=time_frame)))


def reported(measure, index=0, role="unspecified", timepoint=None):
    outcome = ExtractedOutcome(measure=measure, reported_role=role, timepoint_raw=timepoint, quote="q", section="results")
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


class ExactTextEmbedder:
    def embed(self, texts):
        import numpy as np

        vocab = sorted(set(texts))
        return np.array([[1.0 if t == v else 0.0 for v in vocab] for t in texts])


def test_real_conflict_rules_veto_inside_decide():
    decisions = verdict.decide(registered("Systolic blood pressure"), [reported("Diastolic blood pressure", role="primary")], ExactTextEmbedder())
    assert {d.category for d in decisions} == {Category.MISSING_PRIMARY, Category.NEW_PRIMARY}
