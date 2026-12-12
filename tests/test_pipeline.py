import json
import threading
from pathlib import Path

import numpy as np
import pytest

from trialguard import pipeline, registry as registry_mod
from trialguard.extract import ExtractionError
from trialguard.llm import LLMError
from trialguard.models import (
    AlignedOutcome, Category, ExtractedOutcome, Paper, RegisteredOutcome, RegistryRecord, ResolvedIds, Usage,
)

PAPER_TEXT = (
    "Outcome alpha was reported at twelve months. "
    "Outcome beta was reported at twelve months. "
    "Outcome gamma was reported at twelve months."
)


class WordEmbedder:
    def embed(self, texts):
        vocab = sorted({w for t in texts for w in t.split()})
        rows = np.array([[1.0 if w in t.split() else 0.0 for w in vocab] for t in texts])
        return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)


class SamplingLLM:
    def __init__(self, payloads):
        self._payloads = list(payloads)
        self._lock = threading.Lock()
        self._next = 0
        self.calls = 0

    def complete_json(self, prompt, schema):
        with self._lock:
            index = self._next
            self._next += 1
            self.calls += 1
        payload = self._payloads[index]
        if isinstance(payload, BaseException):
            raise payload
        return payload, Usage(input_tokens=10, output_tokens=1, usd=0.001)


def sample(*measures):
    return {
        "outcomes": [
            {
                "measure": measure,
                "metric": None,
                "timepoint_raw": "12 months",
                "reported_role": "unspecified",
                "quote": f"Outcome {measure.split()[0]} was reported at twelve months",
                "section": "results",
            }
            for measure in measures
        ]
    }


def run_audit(monkeypatch, llm):
    ids = ResolvedIds(nct_id="NCT00000001")
    registry = RegistryRecord(
        nct_id="NCT00000001",
        title="t",
        outcomes=(RegisteredOutcome(id="P1", role="primary", measure="registry only outcome"),),
    )
    paper = Paper(source="oa_xml", text=PAPER_TEXT, sections=(), tables=())
    monkeypatch.setattr(pipeline, "resolve", lambda identifier, client: ids)
    monkeypatch.setattr(pipeline, "fetch_registry", lambda nct, client, date: registry)
    monkeypatch.setattr(pipeline, "load_paper", lambda ids, client, pdf: paper)
    return pipeline.audit("NCT00000001", client=None, llm=llm, embedder=WordEmbedder())


def aligned(measure, ok):
    o = ExtractedOutcome(measure=measure, reported_role="primary", quote="q" * 20, section="results")
    return AlignedOutcome(outcome=o, quote_score=100.0 if ok else 50.0, quote_start=0 if ok else None, quote_end=20 if ok else None)


def test_unaligned_outcomes_stay_in_the_result_but_not_in_the_verdict(monkeypatch):
    monkeypatch.setenv("TRIALGUARD_EXTRACT_SAMPLES", "1")
    ids = ResolvedIds(nct_id="NCT00000001")
    registry = RegistryRecord(nct_id="NCT00000001", title="t", outcomes=(RegisteredOutcome(id="P1", role="primary", measure="stroke"),))
    extracted = (aligned("invented outcome", False), aligned("stroke", True))
    monkeypatch.setattr(pipeline, "resolve", lambda identifier, client: ids)
    monkeypatch.setattr(pipeline, "fetch_registry", lambda nct, client, date: registry)
    monkeypatch.setattr(pipeline, "load_paper", lambda ids, client, pdf: Paper(source="oa_xml", text="x", sections=(), tables=()))
    monkeypatch.setattr(pipeline, "extract", lambda paper, llm: (extracted, Usage()))

    result = pipeline.audit("NCT00000001", client=None, llm=None, embedder=WordEmbedder())

    assert result.reported == extracted
    assert [(d.registered_id, d.reported_index, d.category) for d in result.decisions] == [("P1", 1, Category.MATCHED_EXACT)]


def test_default_sample_count_is_three_and_usage_is_summed(monkeypatch):
    monkeypatch.delenv("TRIALGUARD_EXTRACT_SAMPLES", raising=False)
    llm = SamplingLLM(
        [
            sample("alpha outcome", "beta outcome"),
            sample("alpha outcome", "beta outcome"),
            sample("alpha outcome", "gamma outcome"),
        ]
    )

    result = run_audit(monkeypatch, llm)

    assert llm.calls == 3
    assert [o.outcome.measure for o in result.reported] == ["alpha outcome", "beta outcome"]
    assert result.usage.input_tokens == 30
    assert result.usage.output_tokens == 3
    assert result.usage.usd == pytest.approx(0.003)


def test_one_failed_sample_is_dropped_from_a_three_sample_consensus(monkeypatch):
    monkeypatch.setenv("TRIALGUARD_EXTRACT_SAMPLES", "3")
    llm = SamplingLLM(
        [
            sample("alpha outcome", "beta outcome"),
            LLMError("sample failed"),
            sample("alpha outcome", "beta outcome"),
        ]
    )

    result = run_audit(monkeypatch, llm)

    assert llm.calls == 3
    assert [o.outcome.measure for o in result.reported] == ["alpha outcome", "beta outcome"]
    assert result.usage.input_tokens == 20


def test_two_failed_samples_reraise_the_extraction_error(monkeypatch):
    monkeypatch.setenv("TRIALGUARD_EXTRACT_SAMPLES", "3")
    llm = SamplingLLM([LLMError("one"), LLMError("two"), sample("alpha outcome")])

    with pytest.raises(LLMError):
        run_audit(monkeypatch, llm)

    assert llm.calls == 3


def test_reraised_extraction_error_keeps_the_summed_billed_usage(monkeypatch):
    monkeypatch.setenv("TRIALGUARD_EXTRACT_SAMPLES", "3")
    first = ExtractionError("one", Usage(input_tokens=7, output_tokens=2, usd=0.002))
    second = ExtractionError("two", Usage(input_tokens=5, output_tokens=1, usd=0.001))
    llm = SamplingLLM([first, second, sample("alpha outcome")])

    with pytest.raises(ExtractionError) as raised:
        run_audit(monkeypatch, llm)

    assert llm.calls == 3
    assert raised.value.usage == Usage(input_tokens=22, output_tokens=4, usd=0.004)


def test_k1_keeps_the_single_extraction_and_its_order(monkeypatch):
    monkeypatch.setenv("TRIALGUARD_EXTRACT_SAMPLES", "1")
    llm = SamplingLLM([sample("gamma outcome", "alpha outcome")])

    result = run_audit(monkeypatch, llm)

    assert llm.calls == 1
    assert [o.outcome.measure for o in result.reported] == ["gamma outcome", "alpha outcome"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("", 3), ("abc", 3), ("0", 3), ("-2", 3), ("1", 1), ("2", 2), ("5", 5)],
)
def test_extract_sample_count_env_parsing(monkeypatch, raw, expected):
    monkeypatch.setenv("TRIALGUARD_EXTRACT_SAMPLES", raw)

    assert pipeline._extract_samples() == expected


def test_audit_expands_registry_defined_ohss_in_reported_outcome(monkeypatch):
    monkeypatch.setenv("TRIALGUARD_EXTRACT_SAMPLES", "1")
    fixture = Path(__file__).parent / "fixtures" / "registry" / "ctgov_NCT03876145.json"
    record = registry_mod.parse_study(json.loads(fixture.read_text(encoding="utf-8")), None)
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

    result = pipeline.audit(record.nct_id, client=None, llm=None, embedder=WordEmbedder())
    by_reg = {d.registered_id: d for d in result.decisions if d.registered_id is not None}
    assert by_reg["S1"].category == Category.MATCHED_EXACT
    assert by_reg["S1"].reported_index == 0
    assert (None, 1, Category.NEW_SECONDARY) in [
        (d.registered_id, d.reported_index, d.category) for d in result.decisions
    ]
