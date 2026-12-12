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
