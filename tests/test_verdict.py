import os

import numpy as np
import pytest

from trialguard import canon, verdict
from trialguard.models import CanonicalOutcome, Category, MetricClass


class ConceptEmbedder:
    """Texts sharing a first word embed identically; different first words are orthogonal."""

    def embed(self, texts: list[str]) -> np.ndarray:
        concepts = sorted({t.split()[0] for t in texts})
        return np.array([[1.0 if t.split()[0] == c else 0.0 for c in concepts] for t in texts])


def reg(sid, text, role="primary", days=None, metric=MetricClass.UNKNOWN, composite=(), **kw):
    return CanonicalOutcome(
        source_id=sid, side="registered", role=role, raw=text, text=text, tokens=frozenset(text.split()),
        metric_class=metric, timepoint_days=days, is_composite=bool(composite), components=frozenset(composite), **kw,
    )


def rep(index, text, role="unspecified", days=None, metric=MetricClass.UNKNOWN):
    return CanonicalOutcome(
        source_id=f"R{index}", side="reported", role=role, raw=text, text=text, tokens=frozenset(text.split()),
        metric_class=metric, timepoint_days=days,
    )


@pytest.fixture(autouse=True)
def rules(monkeypatch):
    vetoes = {frozenset({"systolic", "diastolic"}): "systolic_vs_diastolic"}

    def conflict(a, b):
        for pair, name in vetoes.items():
            if pair <= (a.tokens | b.tokens) and not pair <= a.tokens and not pair <= b.tokens:
                return name
        return None

    monkeypatch.setattr(canon, "conflict", conflict)
    monkeypatch.setattr(canon, "is_component_of", lambda comp, part: part.text in comp.components)


def run(registered, reported, **kw):
    return verdict.decide(registered, reported, ConceptEmbedder(), **kw)


B, C = MetricClass.BINARY, MetricClass.CONTINUOUS
REGISTERED = [
    reg("P1", "mortality all cause", days=365, metric=B),
    reg("P2", "stroke any"),
    reg("S1", "pain score", role="secondary"),
    reg("S2", "hba1c change", role="secondary", days=84),
    reg("P3", "pressure blood", metric=C),
    reg("P4", "quality of life"),
    reg("S3", "hospitalisation for heart failure", role="secondary"),
]
REPORTED = [
    rep(0, "mortality all cause", role="primary", days=365, metric=B),
    rep(1, "stroke any", role="secondary"),
    rep(2, "pain score", role="primary"),
    rep(3, "hba1c change", days=182),
    rep(4, "pressure blood", metric=B),
    rep(5, "fatigue severity", role="primary"),
    rep(6, "nausea episodes"),
    rep(7, "infusion site reaction").model_copy(update={"kind": "safety_event"}),
]
EXPECTED = {
    ("P1", 0): Category.MATCHED_EXACT,
    ("P2", 1): Category.PRIMARY_DEMOTED,
    ("S1", 2): Category.SECONDARY_PROMOTED,
    ("S2", 3): Category.TIMEPOINT_CHANGED,
    ("P3", 4): Category.METRIC_CHANGED,
    ("P4", None): Category.MISSING_PRIMARY,
    ("S3", None): Category.MISSING_SECONDARY,
    (None, 5): Category.NEW_PRIMARY,
    (None, 6): Category.NEW_SECONDARY,
    (None, 7): Category.REPORTED_NON_ENDPOINT,
}


def test_synthetic_fixture_triggers_all_categories():
    registered = [*REGISTERED, reg("S4", "age", role="secondary")]
    decisions = run(registered, REPORTED, baseline_reported=frozenset({"S4"}))
    assert {(d.registered_id, d.reported_index): d.category for d in decisions} == {
        **EXPECTED, ("S4", None): Category.BASELINE_CHARACTERISTIC,
    }
    assert {d.category for d in decisions} == set(Category)


def test_major_flags_follow_the_prd_stars():
    majors = {d.category for d in run(REGISTERED, REPORTED) if d.major}
    assert majors == {
        Category.PRIMARY_DEMOTED, Category.SECONDARY_PROMOTED, Category.METRIC_CHANGED,
        Category.MISSING_PRIMARY, Category.NEW_PRIMARY,
    }
    assert verdict.is_discrepant(run(REGISTERED, REPORTED))


def test_secondary_metric_change_is_minor():
    decisions = run([reg("S1", "pressure blood", role="secondary", metric=C)], [rep(0, "pressure blood", role="secondary", metric=B)])
    assert [(d.category, d.major) for d in decisions] == [(Category.METRIC_CHANGED, False)]
    assert not verdict.is_discrepant(decisions)


def test_hundred_runs_are_byte_identical():
    outputs = {"".join(d.model_dump_json() for d in run(REGISTERED, REPORTED)) for _ in range(100)}
    assert len(outputs) == 1


def test_pooled_matching_catches_promotion_across_tiers():
    decisions = run([reg("P1", "pain score"), reg("S1", "fatigue severity", role="secondary")],
                    [rep(0, "fatigue severity", role="primary"), rep(1, "pain score", role="secondary")])
    assert [d.category for d in decisions] == [Category.PRIMARY_DEMOTED, Category.SECONDARY_PROMOTED]


def test_conflict_rule_vetoes_an_otherwise_perfect_match():
    decisions = run([reg("P1", "pressure systolic")], [rep(0, "pressure diastolic", role="primary")])
    assert [d.category for d in decisions] == [Category.MISSING_PRIMARY, Category.NEW_PRIMARY]


def test_below_threshold_pairs_never_match():
    decisions = run([reg("P1", "mortality")], [rep(0, "fatigue", role="primary")])
    assert {d.category for d in decisions} == {Category.MISSING_PRIMARY, Category.NEW_PRIMARY}


def test_components_of_a_matched_composite_are_not_new():
    composite = reg("P1", "mace composite", composite=("myocardial infarction", "stroke"))
    decisions = run([composite], [rep(0, "mace composite", role="primary"), rep(1, "myocardial infarction"), rep(2, "stroke")])
    assert [d.category for d in decisions] == [Category.MATCHED_EXACT]


def test_split_timepoints_report_once_and_absorb_extra_reports():
    items = [reg("S1", "hba1c change", role="secondary", days=d) for d in (91, 183, 365)]
    decisions = run(items, [rep(0, "hba1c change", days=183), rep(1, "hba1c change", days=365)])
    assert [(d.registered_id, d.category) for d in decisions] == [("S1", Category.MATCHED_EXACT)]


def test_split_timepoints_all_missing_yield_one_missing_row():
    items = [reg("S1", "hba1c change", role="secondary", days=d) for d in (91, 183)]
    assert [d.category for d in run(items, [])] == [Category.MISSING_SECONDARY]


def test_timepoint_within_ten_percent_is_unchanged():
    decisions = run([reg("P1", "mortality", days=365)], [rep(0, "mortality", days=360)])
    assert [d.category for d in decisions] == [Category.MATCHED_EXACT]
    assert decisions[0].trace.timepoint_bonus == verdict.TIMEPOINT_SAME


def test_abstract_only_mode_suppresses_missing():
    decisions = run(REGISTERED, REPORTED[:1], suppress_missing=True)
    assert not any(d.category in (Category.MISSING_PRIMARY, Category.MISSING_SECONDARY) for d in decisions)


def test_empty_inputs():
    assert run([], []) == ()
    assert [d.category for d in run([], [rep(0, "x", role="secondary")])] == [Category.NEW_SECONDARY]


def test_score_trace_adds_up():
    trace = run([reg("P1", "mortality", days=365, metric=B)], [rep(0, "mortality", role="primary", days=365, metric=B)])[0].trace
    assert trace.total == pytest.approx(trace.base + trace.timepoint_bonus + trace.metric_bonus + trace.role_bonus)
    assert (trace.lexical_f1, trace.cosine, trace.base) == (1.0, 1.0, 1.0)


@pytest.mark.skipif(not os.environ.get("TRIALGUARD_EMBED_TESTS"), reason="loads the ONNX model")
def test_real_embedder_is_deterministic():
    from trialguard.embed import FastEmbedder

    texts = ["all cause mortality", "cardiovascular death", "glycated haemoglobin"]
    a, b = FastEmbedder().embed(texts), FastEmbedder().embed(texts)
    assert np.array_equal(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)


class TableEmbedder:
    def __init__(self, vectors):
        self.vectors = vectors

    def embed(self, texts):
        return np.array([self.vectors[t] for t in texts], dtype=float)


def test_one_exact_match_beats_two_weak_cross_matches():
    y, z = -0.4, (1 - 0.66**2 - 0.16) ** 0.5
    embedder = TableEmbedder({"x y": [1, 0, 0], "y w": [0.66, (1 - 0.66**2) ** 0.5, 0], "x z": [0.66, y, z]})
    registered = [reg("P1", "x y", days=365, metric=B), reg("S1", "y w", role="secondary")]
    reported = [rep(0, "x y", role="primary", days=365, metric=B), rep(1, "x z")]
    decisions = verdict.decide(registered, reported, embedder)
    assert [(d.registered_id, d.reported_index, d.category) for d in decisions] == [
        ("P1", 0, Category.MATCHED_EXACT), ("S1", None, Category.MISSING_SECONDARY), (None, 1, Category.NEW_SECONDARY),
    ]
    assert not any(d.category in (Category.PRIMARY_DEMOTED, Category.SECONDARY_PROMOTED) for d in decisions)


def test_primary_metric_change_is_not_masked_by_timepoint_change():
    decisions = run([reg("P1", "hba1c change", days=84, metric=C)], [rep(0, "hba1c change", role="primary", days=168, metric=B)])
    assert [(d.category, d.major) for d in decisions] == [(Category.METRIC_CHANGED, True)]
    assert verdict.is_discrepant(decisions)


def test_extra_registered_timepoint_is_absorbed_but_a_different_outcome_is_new():
    items = [reg("P1", "hba1c change", days=d, metric=C) for d in (91, 183, 365)]
    reported = [
        rep(0, "hba1c change", role="primary", days=365, metric=C),
        rep(1, "hba1c change", role="primary", days=183, metric=C),
        rep(2, "hba1c responders", role="primary", days=183, metric=B),
    ]
    decisions = run(items, reported)
    assert [(d.registered_id, d.reported_index, d.category, d.absorbed) for d in decisions] == [
        ("P1", 0, Category.MATCHED_EXACT, (1,)), (None, 2, Category.NEW_PRIMARY, ()),
    ]
    assert verdict.is_discrepant(decisions)


def test_split_timepoints_cannot_steal_another_outcomes_match():
    items = [reg("P1", "hba1c change", days=d, metric=C) for d in (91, 183, 365)]
    registered = items + [reg("S1", "hba1c change", role="secondary", days=730, metric=C)]
    reported = [rep(0, "hba1c change", role="primary", days=365, metric=C), rep(1, "hba1c change", role="secondary", days=183, metric=C)]
    decisions = run(registered, reported)
    assert [(d.registered_id, d.reported_index, d.category) for d in decisions] == [
        ("P1", 0, Category.MATCHED_EXACT), ("S1", 1, Category.TIMEPOINT_CHANGED),
    ]


def test_framing_words_do_not_make_different_measures_match():
    embedder = TableEmbedder({"pain score": [1, 0], "depression score": [0.6, 0.8]})
    decisions = verdict.decide(
        [reg("P1", "change from baseline in pain score")], [rep(0, "change from baseline in depression score", role="primary")], embedder,
    )
    assert {d.category for d in decisions} == {Category.MISSING_PRIMARY, Category.NEW_PRIMARY}


def test_framing_only_text_is_kept_rather_than_emptied():
    assert verdict.matching_text("number of participants with") == "number of participants with"


def test_non_endpoint_kind_is_reported_not_hidden():
    registered = [reg("P1", "mortality all cause")]
    reported = [
        rep(0, "fatigue").model_copy(update={"kind": "safety_event"}),
        rep(1, "os by pd l1 expression").model_copy(update={"kind": "subgroup"}),
        rep(2, "nausea episodes"),
    ]
    decisions = run(registered, reported)
    assert [(d.registered_id, d.reported_index, d.category, d.major) for d in decisions] == [
        ("P1", None, Category.MISSING_PRIMARY, True),
        (None, 0, Category.REPORTED_NON_ENDPOINT, False),
        (None, 1, Category.REPORTED_NON_ENDPOINT, False),
        (None, 2, Category.NEW_SECONDARY, False),
    ]


def test_kind_never_hides_a_reported_primary():
    registered = [reg("P1", "mortality all cause")]
    reported = [
        rep(0, "stroke any", role="primary").model_copy(update={"kind": "safety_event"}),
        rep(1, "myocardial infarction", role="primary").model_copy(update={"kind": "subgroup"}),
    ]
    decisions = run(registered, reported)
    new = [d for d in decisions if d.reported_index is not None]
    assert [(d.reported_index, d.category, d.major) for d in new] == [
        (0, Category.NEW_PRIMARY, True),
        (1, Category.NEW_PRIMARY, True),
    ]
    assert verdict.is_discrepant(decisions)


def test_tagged_report_can_still_match_a_registered_outcome():
    registered = [reg("S1", "os by pd l1 expression level", role="secondary")]
    reported = [
        rep(0, "os by pd l1 expression", role="secondary").model_copy(
            update={"kind": "subgroup"}
        )
    ]
    assert [d.category for d in run(registered, reported)] == [Category.MATCHED_EXACT]
