import numpy as np

from trialguard import pipeline
from trialguard.models import (
    AlignedOutcome, Category, ExtractedOutcome, Paper, PaperSection, RegisteredOutcome, RegistryRecord,
    ResolvedIds, Usage,
)


class WordEmbedder:
    def embed(self, texts):
        vocab = sorted({w for t in texts for w in t.split()})
        rows = np.array([[1.0 if w in t.split() else 0.0 for w in vocab] for t in texts])
        return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)


class FakeLLM:
    def __init__(self, outcomes):
        self.outcomes = outcomes

    def complete_json(self, prompt, schema):
        return {"outcomes": list(self.outcomes)}, Usage()


def aligned(measure, ok):
    o = ExtractedOutcome(measure=measure, reported_role="primary", quote="q" * 20, section="results")
    return AlignedOutcome(outcome=o, quote_score=100.0 if ok else 50.0, quote_start=0 if ok else None, quote_end=20 if ok else None)


def outcome(measure, quote, section, role="unspecified"):
    return {
        "measure": measure,
        "metric": None,
        "timepoint_raw": None,
        "reported_role": role,
        "quote": quote,
        "section": section,
    }


def paper_of(*statements, tables=()):
    sections = tuple(PaperSection(name=name, text=text) for name, text in statements)
    text = "\n".join([text for _, text in statements] + list(tables))
    return Paper(source="oa_xml", text=text, sections=sections, tables=tuple(tables))


def run_audit(monkeypatch, paper, outcomes, registry):
    ids = ResolvedIds(nct_id="NCT00000001")
    monkeypatch.setattr(pipeline, "resolve", lambda identifier, client: ids)
    monkeypatch.setattr(pipeline, "fetch_registry", lambda nct, client, date: registry)
    monkeypatch.setattr(pipeline, "load_paper", lambda ids, client, pdf: paper)
    return pipeline.audit(
        "NCT00000001", client=None, llm=FakeLLM(outcomes), embedder=WordEmbedder()
    )


def registry_of(*outcomes):
    return RegistryRecord(nct_id="NCT00000001", title="t", outcomes=tuple(outcomes))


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


BLEEDING_ABSTRACT = "Bleeding was reported in 12% of all participants."
BLEEDING_RESULTS = "Haemorrhage occurred in 12% of the intervention group."
BLEEDING_TABLE = "| Outcome | Intervention | Control |\n| Haemorrhage | 12% | 15% |"


def test_one_verdict_input_per_measure_with_strongest_role_and_best_quote(monkeypatch):
    paper = paper_of(
        ("abstract", BLEEDING_ABSTRACT),
        ("results", BLEEDING_RESULTS),
        tables=(BLEEDING_TABLE,),
    )
    outcomes = [
        outcome("bleeding", BLEEDING_ABSTRACT, "abstract", role="secondary"),
        outcome("hemorrhage", BLEEDING_RESULTS, "results"),
        outcome("haemorrhage", "Haemorrhage | 12% | 15%", "table", role="primary"),
    ]
    captured = {}
    real_decide = pipeline.verdict.decide

    def spy(registered, reported, embedder, **kwargs):
        captured["reported"] = list(reported)
        return real_decide(registered, reported, embedder, **kwargs)

    monkeypatch.setattr(pipeline.verdict, "decide", spy)

    result = run_audit(
        monkeypatch,
        paper,
        outcomes,
        registry_of(RegisteredOutcome(id="P1", role="primary", measure="haemorrhage")),
    )

    assert len(captured["reported"]) == 1
    assert captured["reported"][0].text == "haemorrhage"
    assert captured["reported"][0].role == "primary"
    assert captured["reported"][0].source_id == "R1"
    assert len(result.reported) == 3
    assert [(d.registered_id, d.reported_index, d.category) for d in result.decisions] == [
        ("P1", 1, Category.MATCHED_EXACT)
    ]
    assert result.reported[1].outcome.section == "results"
    assert result.reported[1].outcome.quote == BLEEDING_RESULTS


ET_ABSTRACT = "The clinical pregnancy rate per embryo transfer was 42%."
ET_RESULTS = "The clinical pregnancy rate per embryo transfer was 42% in the treated arm."
CYCLE_RESULTS = "The clinical pregnancy rate per cycle was 35%."


def test_distinct_denominators_survive_the_dedup(monkeypatch):
    paper = paper_of(
        ("abstract", ET_ABSTRACT),
        ("results", "\n".join([ET_RESULTS, CYCLE_RESULTS])),
    )
    outcomes = [
        outcome("clinical pregnancy rate/embryo transfer", ET_ABSTRACT, "abstract"),
        outcome("clinical pregnancy rate / embryo transfer", ET_RESULTS, "results"),
        outcome("clinical pregnancy rate/cycles", CYCLE_RESULTS, "results"),
    ]

    result = run_audit(monkeypatch, paper, outcomes, registry_of())

    assert len(result.decisions) == 2
    assert all(d.category is Category.NEW_SECONDARY for d in result.decisions)
    kept = [result.reported[d.reported_index].outcome.measure for d in result.decisions]
    assert sum("embryo transfer" in measure for measure in kept) == 1
    assert sum("cycles" in measure for measure in kept) == 1


def test_duplicate_indices_still_point_at_their_reported_entries(monkeypatch):
    paper = paper_of(
        ("abstract", BLEEDING_ABSTRACT),
        ("results", "\n".join([BLEEDING_RESULTS, CYCLE_RESULTS])),
    )
    outcomes = [
        outcome("invented outcome", "No such sentence appears anywhere in this paper.", "results"),
        outcome("bleeding", BLEEDING_ABSTRACT, "abstract"),
        outcome("hemorrhage", BLEEDING_RESULTS, "results"),
        outcome("clinical pregnancy rate/cycles", CYCLE_RESULTS, "results"),
    ]
    registry = registry_of(
        RegisteredOutcome(id="P1", role="primary", measure="haemorrhage"),
        RegisteredOutcome(id="P2", role="primary", measure="clinical pregnancy rate/cycles"),
    )

    result = run_audit(monkeypatch, paper, outcomes, registry)

    assert len(result.reported) == 4
    assert not result.reported[0].aligned
    assert len(result.decisions) == 2
    assert [(d.registered_id, d.reported_index, d.category) for d in result.decisions] == [
        ("P1", 2, Category.MATCHED_EXACT),
        ("P2", 3, Category.MATCHED_EXACT),
    ]
    assert result.reported[2].outcome.quote == BLEEDING_RESULTS
    assert result.reported[3].outcome.measure == "clinical pregnancy rate/cycles"
