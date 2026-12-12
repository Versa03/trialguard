"""FR-1/FR-2 acceptance tests. Every network call is replayed from tests/fixtures/registry."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from trialguard.models import DriftFlag, ResolvedIds
from trialguard.registry import UnresolvedIdentifier, drift_flags, fetch_registry, parse_study, resolve

FIXTURES = Path(__file__).parent / "fixtures" / "registry"
MANIFEST: dict[str, dict[str, str]] = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))

PAIRS = [
    {
        "nct": "NCT03876145",
        "pmid": "37340371",
        "pmcid": "PMC10283261",
        "doi": "10.1186/s12905-023-02473-2",
        "publication_date": date(2023, 6, 20),
    },
    {
        "nct": "NCT04336007",
        "pmid": "36361500",
        "pmcid": "PMC9656992",
        "doi": "10.3390/ijerph192114620",
        "publication_date": date(2022, 11, 7),
    },
    {
        "nct": "NCT04492748",
        "pmid": "36536333",
        "pmcid": "PMC9764482",
        "doi": "10.1186/s12891-022-06089-9",
        "publication_date": date(2022, 12, 20),
    },
    {
        "nct": "NCT03852537",
        "pmid": "34983600",
        "pmcid": "PMC8724733",
        "doi": "10.1186/s13054-021-03873-2",
        "publication_date": date(2022, 1, 4),
    },
    {
        "nct": "NCT01799733",
        "pmid": "36520251",
        "pmcid": "PMC9908689",
        "doi": "10.1007/s00737-022-01283-z",
        "publication_date": date(2022, 12, 15),
    },
]


def load(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def fixture_client(overrides: dict[str, Any] | None = None) -> httpx.Client:
    """Replay recorded responses; `overrides` maps the routing key to a replacement payload."""

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        if request.url.path.endswith("/europepmc/webservices/rest/search"):
            bucket, key = "epmc", params["query"]
        elif request.url.path.endswith("/api/v2/studies"):
            bucket, key = "searches", params["query.term"]
        else:
            bucket, key = "studies", request.url.path.rsplit("/", 1)[-1]
        if overrides and key in overrides:
            return httpx.Response(200, json=overrides[key])
        if key not in MANIFEST[bucket]:
            raise AssertionError(f"no recorded fixture for {bucket}[{key!r}]")
        return httpx.Response(200, json=load(MANIFEST[bucket][key]))

    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize("pair", PAIRS, ids=lambda pair: pair["nct"])
@pytest.mark.parametrize("identifier_type", ["nct", "pmid", "pmcid", "doi"])
def test_resolves_known_pairs_from_every_identifier_type(pair: dict, identifier_type: str) -> None:
    with fixture_client() as client:
        resolved = resolve(pair[identifier_type], client)
    assert resolved == ResolvedIds(
        nct_id=pair["nct"],
        pmid=pair["pmid"],
        pmcid=pair["pmcid"],
        doi=pair["doi"],
        publication_date=pair["publication_date"],
    )


def test_nct_id_is_case_insensitive() -> None:
    with fixture_client() as client:
        assert resolve("nct03876145", client).nct_id == "NCT03876145"


def test_paper_without_nct_in_abstract_falls_back_to_registry_references() -> None:
    pmid = PAIRS[0]["pmid"]
    key = f"EXT_ID:{pmid} AND SRC:MED"
    payload = load(MANIFEST["epmc"][key])
    for hit in payload["resultList"]["result"]:
        hit.pop("abstractText", None)

    with fixture_client({key: payload}) as client:
        resolved = resolve(pmid, client)

    assert resolved.nct_id == PAIRS[0]["nct"]
    assert resolved.pmid == pmid


def test_unlinked_paper_raises() -> None:
    with fixture_client() as client, pytest.raises(UnresolvedIdentifier):
        resolve("42694505", client)


def test_unknown_doi_raises() -> None:
    query = 'DOI:"10.9999/not-a-paper"'
    with fixture_client({query: {"resultList": {"result": []}}}) as client:
        with pytest.raises(UnresolvedIdentifier):
            resolve("10.9999/not-a-paper", client)


def test_malformed_nct_id_raises_without_a_request() -> None:
    with pytest.raises(UnresolvedIdentifier):
        resolve("NCT123", fixture_client())


def test_nct_without_a_linked_publication_raises() -> None:
    study = {"protocolSection": {"identificationModule": {"nctId": "NCT00000002"}}}
    with fixture_client({"NCT00000002": study}) as client:
        with pytest.raises(UnresolvedIdentifier):
            resolve("NCT00000002", client)


def test_non_200_study_response_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"message": "not found"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            fetch_registry("NCT99999999", client, None)


def test_fetch_registry_parses_outcomes_dates_and_pmids() -> None:
    with fixture_client() as client:
        record = fetch_registry("NCT03876145", client, date(2023, 6, 20))

    assert record.nct_id == "NCT03876145"
    assert record.title == "The Four Methods of Ovarian Stimulation in Patients With Polycystic Ovarian Syndrome"
    assert [outcome.id for outcome in record.outcomes] == ["P1", "P2", "P3", "S1", "S2", "S3"]
    assert [outcome.role for outcome in record.outcomes[:3]] == ["primary"] * 3
    assert [outcome.role for outcome in record.outcomes[3:]] == ["secondary"] * 3
    assert record.outcomes[0].measure == "Fertilization rate"
    assert record.outcomes[0].time_frame.startswith("16-18 hours")
    assert record.first_posted == date(2019, 3, 15)
    assert record.primary_completion == date(2019, 5, 5)
    assert record.last_update_posted == date(2021, 4, 20)
    assert record.pmids == ("37340371",)
    assert record.drift_flags == ()


def test_parse_study_handles_month_only_dates_and_multi_outcome_lists() -> None:
    record = parse_study(load("ctgov_NCT04336007.json"), None)

    assert record.primary_completion == date(2021, 5, 1)
    assert [outcome.id for outcome in record.outcomes] == [f"P{i}" for i in range(1, 7)] + [
        f"S{i}" for i in range(1, 11)
    ]


def test_parse_study_accepts_year_only_and_missing_dates() -> None:
    study = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT00000001"},
            "statusModule": {
                "studyFirstPostDateStruct": {"date": "2020"},
                "primaryCompletionDateStruct": {},
                "lastUpdatePostDateStruct": None,
            },
            "outcomesModule": {},
        }
    }

    record = parse_study(study, None)

    assert record.first_posted == date(2020, 1, 1)
    assert record.primary_completion is None
    assert record.last_update_posted is None
    assert record.outcomes == ()
    assert record.pmids == ()


def test_drift_fixture_produces_both_flags() -> None:
    record = parse_study(load("ctgov_drift_both.json"), date(2022, 12, 20))

    assert record.drift_flags == (
        DriftFlag.REGISTERED_AFTER_COMPLETION,
        DriftFlag.REGISTRY_UPDATED_AFTER_PUBLICATION,
    )


def test_registry_updated_flag_requires_a_publication_date() -> None:
    record = parse_study(load("ctgov_drift_both.json"), None)

    assert record.drift_flags == (DriftFlag.REGISTERED_AFTER_COMPLETION,)
    assert drift_flags(record, None) == (DriftFlag.REGISTERED_AFTER_COMPLETION,)
