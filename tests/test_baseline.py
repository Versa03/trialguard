from trialguard.baseline import SCHEMA, to_decisions
from trialguard.models import Category, RegisteredOutcome, RegistryRecord


def registry():
    return RegistryRecord(
        nct_id="NCT00000001",
        title="t",
        outcomes=(
            RegisteredOutcome(id="P1", role="primary", measure="Mortality"),
            RegisteredOutcome(id="S1", role="secondary", measure="Pain"),
        ),
    )


def test_every_registered_outcome_gets_one_decision_and_omissions_count_as_missing() -> None:
    payload = {
        "registered": [{"id": "P1", "category": "PRIMARY_DEMOTED"}, {"id": "P1", "category": "MATCHED_EXACT"}, {"id": "X9", "category": "MATCHED_EXACT"}],
        "new": [{"measure": "live birth", "role": "primary"}, {"measure": "nausea", "role": "secondary"}],
    }
    decisions = to_decisions(payload, registry())
    assert [(d.registered_id, d.category, d.major) for d in decisions] == [
        ("P1", Category.PRIMARY_DEMOTED, True),
        ("S1", Category.MISSING_SECONDARY, False),
        (None, Category.NEW_PRIMARY, True),
        (None, Category.NEW_SECONDARY, False),
    ]


def test_schema_offers_only_registered_categories() -> None:
    enum = SCHEMA["properties"]["registered"]["items"]["properties"]["category"]["enum"]
    assert "NEW_PRIMARY" not in enum and "MATCHED_EXACT" in enum


import pytest

from trialguard import baseline
from trialguard.llm import LLMResponseError
from trialguard.models import Paper, ResolvedIds, Usage


@pytest.mark.parametrize(
    "payload",
    [
        {},
        [],
        "registered",
        {"registered": [], "new": []},
        {"registered": [{"id": "P1", "category": "NEW_PRIMARY"}], "new": []},
        {"registered": [{"id": "P1", "category": "MATCHED_EXACT"}], "new": ["nausea"]},
    ],
)
def test_malformed_baseline_output_is_rejected(payload) -> None:
    with pytest.raises(ValueError):
        to_decisions(payload, registry())


def test_failed_attempt_spend_is_counted(monkeypatch) -> None:
    monkeypatch.setattr(baseline, "resolve", lambda identifier, client: ResolvedIds(nct_id="NCT00000001"))
    monkeypatch.setattr(baseline, "fetch_registry", lambda nct, client, date: registry())
    monkeypatch.setattr(baseline, "load_paper", lambda ids, client, pdf: Paper(source="oa_xml", text="x", sections=(), tables=()))

    class LLM:
        calls = 0

        def complete_json(self, prompt, schema):
            LLM.calls += 1
            if LLM.calls == 1:
                raise LLMResponseError("truncated", Usage(usd=0.01))
            return {"registered": [{"id": "P1", "category": "MATCHED_EXACT"}], "new": []}, Usage(usd=0.01)

    result = baseline.audit_llm_only("NCT00000001", client=None, llm=LLM())
    assert result.usage.usd == pytest.approx(0.02)
