import numpy as np

from trialguard import pipeline
from trialguard.models import (
    AlignedOutcome, Category, ExtractedOutcome, Paper, RegisteredOutcome, RegistryRecord, ResolvedIds, Usage,
)


class WordEmbedder:
    def embed(self, texts):
        vocab = sorted({w for t in texts for w in t.split()})
        rows = np.array([[1.0 if w in t.split() else 0.0 for w in vocab] for t in texts])
        return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)


def aligned(measure, ok):
    o = ExtractedOutcome(measure=measure, reported_role="primary", quote="q" * 20, section="results")
    return AlignedOutcome(outcome=o, quote_score=100.0 if ok else 50.0, quote_start=0 if ok else None, quote_end=20 if ok else None)


def test_unaligned_outcomes_stay_in_the_result_but_not_in_the_verdict(monkeypatch):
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
