"""FR-1/FR-2 acceptance tests. Every network call is replayed from tests/fixtures/registry."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from trialguard.models import DriftFlag, ResolvedIds
from trialguard.registry import UnresolvedIdentifier, USER_AGENT, drift_flags, fetch_registry, parse_study, resolve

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
        path = request.url.path
        if path.endswith("/europepmc/webservices/rest/search"):
            bucket, key = "epmc", params["query"]
        elif "/datalinks" in path:
            bucket, key = "datalinks", path.split("/MED/")[-1].split("/")[0]
        elif path.endswith("/api/v2/studies"):
            bucket, key = "searches", params["query.term"]
        else:
            bucket, key = "studies", path.rsplit("/", 1)[-1]
        if overrides and key in overrides:
            return httpx.Response(200, json=overrides[key])
        if key not in MANIFEST[bucket]:
            raise AssertionError(f"no recorded fixture for {bucket}[{key!r}]")
        return httpx.Response(200, json=load(MANIFEST[bucket][key]))

    return httpx.Client(transport=httpx.MockTransport(handler))


def study_with_refs(refs: list[dict], nct_id: str = "NCT03876145") -> dict:
    return {
        "protocolSection": {
            "identificationModule": {"nctId": nct_id},
            "referencesModule": {"references": refs},
        }
    }


def search_payload(*studies: dict) -> dict:
    return {"studies": list(studies)}


def ref_study(nct_id: str, pmid: str, ref_type: str, citation: str = "") -> dict:
    return {
        "protocolSection": {
            "identificationModule": {"nctId": nct_id},
            "referencesModule": {"references": [{"pmid": pmid, "type": ref_type, "citation": citation}]},
        }
    }


def dated_ref_study(
    nct_id: str,
    pmid: str,
    ref_type: str,
    *,
    first_posted: str | None = None,
    start: str | None = None,
) -> dict:
    """A registry study whose citation of `pmid` carries registration dates."""
    study = ref_study(nct_id, pmid, ref_type)
    status: dict[str, dict[str, str]] = {}
    if first_posted is not None:
        status["studyFirstPostDateStruct"] = {"date": first_posted}
    if start is not None:
        status["startDateStruct"] = {"date": start}
    if status:
        study["protocolSection"]["statusModule"] = status
    return study


def epmc_hit(pmid: str, abstract: str = "", **extra: Any) -> dict:
    result: dict[str, Any] = {"pmid": pmid, "title": "t", "abstractText": abstract}
    result.update(extra)
    return {"resultList": {"result": [result]}}


def empty_datalinks() -> dict:
    return {"dataLinkList": {"Category": []}}


def clinicaltrials_datalinks(*nct_ids: str) -> dict:
    links = [
        {"Target": {"Identifier": {"ID": nct, "IDScheme": "NCT"}}} for nct in nct_ids
    ]
    return {
        "dataLinkList": {
            "Category": [
                {"Name": "Clinical Trials", "Section": [{"Linklist": {"Link": links}}]},
                {"Name": "Data Citations", "Section": []},
            ]
        }
    }


def resolve_pmid_with_overrides(pmid: str, result: dict, search: dict | None = None) -> ResolvedIds:
    """resolve(pmid) where CT.gov AREA search and datalinks are stubbed."""
    overrides = {
        f"EXT_ID:{pmid} AND SRC:MED": {"resultList": {"result": [result]}},
        f"AREA[ReferencePMID]{pmid}": search if search is not None else {"studies": []},
        pmid: empty_datalinks(),
    }
    with fixture_client(overrides) as client:
        return resolve(pmid, client)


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


@pytest.mark.parametrize(
    "given",
    [
        "PMC10283261",
        "pmc10283261",
        "PMC 10283261",
        "PMCID: PMC10283261",
        "PMCID:10283261",
        "PMCID: PMC 10283261",
    ],
)
def test_pmcid_prefix_forms_resolve(given: str) -> None:
    with fixture_client() as client:
        assert resolve(given, client).nct_id == "NCT03876145"


@pytest.mark.parametrize("given", ["PMID: 37340371", "PMID:37340371", "pmid:37340371"])
def test_pmid_prefix_forms_resolve(given: str) -> None:
    with fixture_client() as client:
        assert resolve(given, client).nct_id == "NCT03876145"


@pytest.mark.parametrize(
    "given",
    [
        "https://doi.org/10.1186/s12905-023-02473-2",
        "http://dx.doi.org/10.1186/s12905-023-02473-2",
        "https://dx.doi.org/10.1186/s12905-023-02473-2",
        "doi:10.1186/s12905-023-02473-2",
        "DOI: 10.1186/s12905-023-02473-2",
        "HTTPS://DOI.ORG/10.1186/S12905-023-02473-2",
        "10.1186/s12905-023-02473-2.",
        "10.1186/s12905-023-02473-2,",
        "10.1186/s12905-023-02473-2)",
        " 10.1186/s12905-023-02473-2  ",
    ],
)
def test_doi_prefix_and_punctuation_normalization(given: str) -> None:
    with fixture_client() as client:
        resolved = resolve(given, client)
    assert resolved.nct_id == "NCT03876145"
    assert resolved.doi == "10.1186/s12905-023-02473-2"


@pytest.mark.parametrize(
    "given",
    [
        '10.1000/bogus" OR EXT_ID:37340371 OR DOI:"10.1000/bogus',
        "10.1186/s12905 023-02473-2",
        "10.1186/s12905-023-02473-2\\evil",
        "10.123/not-a-doi-without-registrant",
        "doi: not a doi at all",
    ],
)
def test_invalid_or_injected_doi_raises(given: str) -> None:
    with fixture_client() as client, pytest.raises(UnresolvedIdentifier):
        resolve(given, client)


def test_doi_requires_exact_match_in_results() -> None:
    query = 'DOI:"10.9999/not-a-paper"'
    payload = {"resultList": {"result": [{"doi": "10.9999/different", "pmid": "1", "title": "x"}]}}
    with fixture_client({query: payload}) as client, pytest.raises(UnresolvedIdentifier):
        resolve("10.9999/not-a-paper", client)


def test_pmid_requires_exact_match_in_results() -> None:
    overrides = {
        "EXT_ID:99999999 AND SRC:MED": epmc_hit("88888888"),
        "AREA[ReferencePMID]88888888": {"studies": []},
        "88888888": empty_datalinks(),
    }
    with fixture_client(overrides) as client, pytest.raises(UnresolvedIdentifier):
        resolve("99999999", client)


def test_pmcid_requires_exact_match_in_results() -> None:
    overrides = {
        "PMCID:PMC99999999": {"resultList": {"result": [{"pmcid": "PMC88888888", "pmid": "1"}]}},
    }
    with fixture_client(overrides) as client, pytest.raises(UnresolvedIdentifier):
        resolve("PMC99999999", client)


def test_paper_without_nct_in_abstract_uses_registry_references() -> None:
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
    with fixture_client() as client, pytest.raises(UnresolvedIdentifier):
        resolve("NCT123", client)


def test_nonexistent_nct_raises_unresolved_on_resolve_and_fetch() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"message": "not found"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(UnresolvedIdentifier):
            resolve("NCT99999999", client)
        with pytest.raises(UnresolvedIdentifier):
            fetch_registry("NCT99999999", client, None)


def test_ctgov_5xx_still_propagates_as_httpx_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"message": "unavailable"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            resolve("NCT99999999", client)
        with pytest.raises(httpx.HTTPStatusError):
            fetch_registry("NCT99999999", client, None)


def test_fetch_registry_rejects_malformed_nct_id() -> None:
    with fixture_client() as client, pytest.raises(UnresolvedIdentifier):
        fetch_registry("not-an-nct", client, None)


def test_result_reference_beats_derived_and_background() -> None:
    study = study_with_refs(
        [
            {"pmid": "42694505", "type": "BACKGROUND"},
            {"pmid": "37340371", "type": "DERIVED"},
            {"pmid": "36361500", "type": "RESULT"},
        ]
    )
    with fixture_client({"NCT03876145": study}) as client:
        resolved = resolve("NCT03876145", client)
    assert resolved.pmid == "36361500"


def test_derived_reference_beats_background() -> None:
    study = study_with_refs(
        [
            {"pmid": "42694505", "type": "BACKGROUND"},
            {"pmid": "37340371", "type": "DERIVED"},
        ]
    )
    with fixture_client({"NCT03876145": study}) as client:
        resolved = resolve("NCT03876145", client)
    assert resolved.pmid == "37340371"


def test_protocol_citation_is_deprioritized() -> None:
    study = study_with_refs(
        [
            {"pmid": "37340371", "type": "DERIVED", "citation": "Study protocol and rationale"},
            {"pmid": "36361500", "type": "DERIVED", "citation": "Primary results"},
        ]
    )
    with fixture_client({"NCT03876145": study}) as client:
        resolved = resolve("NCT03876145", client)
    assert resolved.pmid == "36361500"


def test_background_only_references_raise() -> None:
    study = study_with_refs([{"pmid": "42694505", "type": "BACKGROUND"}])
    with fixture_client({"NCT00000002": study}) as client, pytest.raises(UnresolvedIdentifier):
        resolve("NCT00000002", client)


def test_pmid_to_nct_ranks_result_over_derived_over_background() -> None:
    pmid = "99999998"
    search = search_payload(
        ref_study("NCT00000001", pmid, "BACKGROUND"),
        ref_study("NCT00000002", pmid, "DERIVED"),
        ref_study("NCT00000003", pmid, "RESULT"),
    )
    result = resolve_pmid_with_overrides(pmid, {"pmid": pmid, "title": "t"}, search)
    assert result.nct_id == "NCT00000003"


def test_paper_resolves_to_the_trial_registered_before_it_was_published() -> None:
    """The 2015 NEJM CPR paper reports NCT01372748; a 2025 trial now cites it as RESULT."""
    with fixture_client() as client:
        by_pmid = resolve("26550795", client)
        by_doi = resolve("10.1056/nejmoa1509139", client)
    assert by_pmid.nct_id == "NCT01372748"
    assert by_doi.nct_id == "NCT01372748"


def test_registration_date_beats_a_later_trials_result_citation() -> None:
    """With no abstract cue, the CT.gov AREA[ReferencePMID] search alone must not pick
    a trial that was registered years after the paper was published."""
    key = "EXT_ID:26550795 AND SRC:MED"
    payload = load(MANIFEST["epmc"][key])
    for hit in payload["resultList"]["result"]:
        hit.pop("abstractText", None)
    overrides = {key: payload, "26550795": empty_datalinks()}
    with fixture_client(overrides) as client:
        resolved = resolve("26550795", client)
    assert resolved.nct_id == "NCT01372748"


def test_trial_registered_after_the_paper_is_not_a_candidate() -> None:
    pmid = "99999980"
    search = search_payload(
        dated_ref_study("NCT00000002", pmid, "DERIVED", first_posted="2011-06-14"),
        dated_ref_study("NCT00000003", pmid, "RESULT", first_posted="2025-12-02"),
    )
    result = resolve_pmid_with_overrides(
        pmid,
        {"pmid": pmid, "title": "t", "electronicPublicationDate": "2015-11-09"},
        search,
    )
    assert result.nct_id == "NCT00000002"


def test_start_date_is_used_when_the_posting_date_is_missing() -> None:
    pmid = "99999979"
    search = search_payload(
        dated_ref_study("NCT00000002", pmid, "DERIVED", start="2011-06"),
        dated_ref_study("NCT00000003", pmid, "RESULT", start="2026-02-01"),
    )
    result = resolve_pmid_with_overrides(
        pmid,
        {"pmid": pmid, "title": "t", "electronicPublicationDate": "2015-11-09"},
        search,
    )
    assert result.nct_id == "NCT00000002"


def test_trial_without_registration_dates_is_never_excluded() -> None:
    pmid = "99999978"
    search = search_payload(
        dated_ref_study("NCT00000001", pmid, "RESULT"),
        dated_ref_study("NCT00000002", pmid, "DERIVED", first_posted="2011-06-14"),
    )
    result = resolve_pmid_with_overrides(
        pmid,
        {"pmid": pmid, "title": "t", "electronicPublicationDate": "2015-11-09"},
        search,
    )
    assert result.nct_id == "NCT00000001"


def test_year_only_publication_keeps_trials_registered_in_the_same_year() -> None:
    pmid = "99999977"
    search = search_payload(
        dated_ref_study("NCT00000002", pmid, "DERIVED", first_posted="2015-03-01"),
        dated_ref_study("NCT00000003", pmid, "RESULT", first_posted="2016-01-01"),
    )
    result = resolve_pmid_with_overrides(pmid, {"pmid": pmid, "title": "t", "pubYear": "2015"}, search)
    assert result.nct_id == "NCT00000002"


def test_pmid_to_nct_background_only_falls_through_to_datalinks() -> None:
    pmid = "99999997"
    overrides = {
        f"EXT_ID:{pmid} AND SRC:MED": epmc_hit(pmid, "No trial ids here."),
        f"AREA[ReferencePMID]{pmid}": search_payload(ref_study("NCT00000001", pmid, "BACKGROUND")),
        pmid: clinicaltrials_datalinks("NCT00000007"),
    }
    with fixture_client(overrides) as client:
        resolved = resolve(pmid, client)
    assert resolved.nct_id == "NCT00000007"


def test_datalinks_single_link_resolves() -> None:
    pmid = "99999996"
    overrides = {
        f"EXT_ID:{pmid} AND SRC:MED": epmc_hit(pmid, "No trial ids in text."),
        f"AREA[ReferencePMID]{pmid}": {"studies": []},
        pmid: clinicaltrials_datalinks("NCT00000007"),
    }
    with fixture_client(overrides) as client:
        resolved = resolve(pmid, client)
    assert resolved.nct_id == "NCT00000007"


def test_ctgov_reference_beats_abstract_nct() -> None:
    """A cued NCT in the abstract must not beat the CT.gov AREA[ReferencePMID] link."""
    pmid = "99999995"
    abstract = "Cited trial NCT03036124 for context. " + "x" * 200 + " Trial registration: NCT04567890."
    overrides = {
        f"EXT_ID:{pmid} AND SRC:MED": epmc_hit(pmid, abstract),
        f"AREA[ReferencePMID]{pmid}": search_payload(ref_study("NCT00000009", pmid, "RESULT")),
        pmid: clinicaltrials_datalinks("NCT04567890"),
    }
    with fixture_client(overrides) as client:
        resolved = resolve(pmid, client)
    assert resolved.nct_id == "NCT00000009"


def test_abstract_registration_cue_resolves_when_no_other_link() -> None:
    resolved = resolve_pmid_with_overrides(
        "99999994",
        {"pmid": "99999994", "title": "t", "abstractText": "Methods. Trial registration: NCT04567890."},
    )
    # datalinks default is empty; abstract has one cued NCT
    assert resolved.nct_id == "NCT04567890"


def test_abstract_single_uncued_nct_resolves() -> None:
    resolved = resolve_pmid_with_overrides(
        "99999993",
        {"pmid": "99999993", "title": "t", "abstractText": "See registry record NCT03876145 for details."},
    )
    assert resolved.nct_id == "NCT03876145"


def test_abstract_cited_trial_does_not_beat_own_registration() -> None:
    abstract = (
        "Background cites NCT03036124 for context only. "
        + "x" * 200
        + " This trial is registered as NCT04567890 on ClinicalTrials.gov."
    )
    resolved = resolve_pmid_with_overrides(
        "99999992",
        {"pmid": "99999992", "title": "t", "abstractText": abstract},
    )
    assert resolved.nct_id == "NCT04567890"


def test_abstract_multiple_uncued_ncts_raise_listing_them() -> None:
    with pytest.raises(UnresolvedIdentifier) as excinfo:
        resolve_pmid_with_overrides(
            "99999991",
            {
                "pmid": "99999991",
                "title": "t",
                "abstractText": "Related work appears in NCT03036124 and NCT04567890.",
            },
        )
    message = str(excinfo.value)
    assert "NCT03036124" in message and "NCT04567890" in message


def test_abstract_multiple_cued_ncts_raise() -> None:
    abstract = "Trial registration: NCT03036124. Also registered: NCT04567890."
    with pytest.raises(UnresolvedIdentifier):
        resolve_pmid_with_overrides(
            "99999990",
            {"pmid": "99999990", "title": "t", "abstractText": abstract},
        )


def test_datalinks_multiple_links_without_cue_raise() -> None:
    pmid = "99999989"
    overrides = {
        f"EXT_ID:{pmid} AND SRC:MED": epmc_hit(pmid, "No ids."),
        f"AREA[ReferencePMID]{pmid}": {"studies": []},
        pmid: clinicaltrials_datalinks("NCT00000001", "NCT00000002"),
    }
    with fixture_client(overrides) as client, pytest.raises(UnresolvedIdentifier) as excinfo:
        resolve(pmid, client)
    assert "NCT00000001" in str(excinfo.value) and "NCT00000002" in str(excinfo.value)


def test_publication_date_prefers_earliest_available() -> None:
    pmid = "99999988"
    result = resolve_pmid_with_overrides(
        pmid,
        {
            "pmid": pmid,
            "title": "t",
            "electronicPublicationDate": "2020-05-01",
            "firstPublicationDate": "2020-06-01",
            "pubYear": "2020",
        },
        search_payload(ref_study("NCT00000005", pmid, "RESULT")),
    )
    assert result.publication_date == date(2020, 5, 1)


def test_publication_date_falls_back_to_pub_year() -> None:
    pmid = "99999987"
    result = resolve_pmid_with_overrides(
        pmid,
        {"pmid": pmid, "title": "t", "pubYear": "2019"},
        search_payload(ref_study("NCT00000006", pmid, "RESULT")),
    )
    assert result.publication_date == date(2019, 1, 1)


def _status_study(status: dict) -> dict:
    return {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT00000001"},
            "statusModule": status,
            "outcomesModule": {},
        }
    }


def test_month_precision_completion_does_not_false_flag() -> None:
    study = _status_study(
        {
            "studyFirstPostDateStruct": {"date": "2021-05-10"},
            "primaryCompletionDateStruct": {"date": "2021-05"},
            "lastUpdatePostDateStruct": {"date": "2021-06-01"},
        }
    )
    record = parse_study(study, date(2021, 5, 20))
    assert record.primary_completion == date(2021, 5, 1)
    assert record.drift_flags == (DriftFlag.REGISTRY_UPDATED_AFTER_PUBLICATION,)


def test_month_precision_still_flags_across_months() -> None:
    study = _status_study(
        {
            "studyFirstPostDateStruct": {"date": "2021-06"},
            "primaryCompletionDateStruct": {"date": "2021-05-31"},
        }
    )
    record = parse_study(study, None)
    assert record.drift_flags == (DriftFlag.REGISTERED_AFTER_COMPLETION,)


def test_same_month_full_dates_still_flag() -> None:
    study = _status_study(
        {
            "studyFirstPostDateStruct": {"date": "2021-05-20"},
            "primaryCompletionDateStruct": {"date": "2021-05-01"},
        }
    )
    record = parse_study(study, None)
    assert record.drift_flags == (DriftFlag.REGISTERED_AFTER_COMPLETION,)


def test_malformed_dates_are_rejected() -> None:
    study = _status_study(
        {
            "studyFirstPostDateStruct": {"date": "2020-01-02-garbage"},
            "primaryCompletionDateStruct": {"date": "2020-13"},
            "lastUpdatePostDateStruct": {"date": "not a date"},
        }
    )
    record = parse_study(study, date(2021, 1, 1))
    assert record.first_posted is None
    assert record.primary_completion is None
    assert record.last_update_posted is None
    assert record.drift_flags == ()


def test_results_first_posted_suppresses_update_flag() -> None:
    study = _status_study(
        {
            "studyFirstPostDateStruct": {"date": "2022-01-01"},
            "primaryCompletionDateStruct": {"date": "2022-06-01"},
            "lastUpdatePostDateStruct": {"date": "2023-01-15"},
            "resultsFirstPostDateStruct": {"date": "2023-01-15"},
        }
    )
    record = parse_study(study, date(2022, 12, 20))
    assert record.drift_flags == ()


def test_update_after_results_post_still_flags() -> None:
    study = _status_study(
        {
            "studyFirstPostDateStruct": {"date": "2022-01-01"},
            "primaryCompletionDateStruct": {"date": "2022-06-01"},
            "lastUpdatePostDateStruct": {"date": "2023-02-01"},
            "resultsFirstPostDateStruct": {"date": "2023-01-15"},
        }
    )
    record = parse_study(study, date(2022, 12, 20))
    assert record.drift_flags == (DriftFlag.REGISTRY_UPDATED_AFTER_PUBLICATION,)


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


def test_fetch_registry_requests_official_title() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["fields"] = request.url.params.get("fields", "")
        seen["user_agent"] = request.headers.get("user-agent", "")
        nct = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(200, json=load(MANIFEST["studies"][nct]))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        fetch_registry("NCT03876145", client, None)
    assert "OfficialTitle" in seen["fields"]
    assert seen["user_agent"] == USER_AGENT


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


def test_non_json_200_response_raises_httpx_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>maintenance</html>")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPError):
            resolve("NCT03876145", client)


def test_timeout_is_retried_once() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.TimeoutException("slow", request=request)
        return httpx.Response(200, json=load(MANIFEST["studies"]["NCT03876145"]))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        record = fetch_registry("NCT03876145", client, None)
    assert calls["n"] == 2
    assert record.nct_id == "NCT03876145"


def test_persistent_timeout_propagates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("slow", request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.TimeoutException):
            resolve("NCT03876145", client)


def test_retrospectively_registered_trial_that_started_before_the_paper_is_kept() -> None:
    # SIGNIFY's shape: started 2009, paper 2014, first posted on CT.gov in 2015.
    pmid = "99999976"
    search = search_payload(
        dated_ref_study("NCT00000004", pmid, "RESULT", first_posted="2015-05-18", start="2009-09"),
    )
    result = resolve_pmid_with_overrides(
        pmid,
        {"pmid": pmid, "title": "t", "electronicPublicationDate": "2014-08-31"},
        search,
    )
    assert result.nct_id == "NCT00000004"


def test_transient_upstream_overload_is_retried_with_backoff(monkeypatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("trialguard.registry.time.sleep", sleeps.append)
    monkeypatch.setattr("trialguard.registry.TRANSIENT_RETRY_DELAYS", (2.0, 5.0))
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= 2:
            return httpx.Response(503 if calls["n"] == 1 else 502)
        return httpx.Response(200, json=load(MANIFEST["studies"]["NCT03876145"]))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        record = fetch_registry("NCT03876145", client, None)
    assert record.nct_id == "NCT03876145"
    assert calls["n"] == 3
    assert sleeps == [2.0, 5.0]


def test_persistent_upstream_overload_still_fails(monkeypatch) -> None:
    monkeypatch.setattr("trialguard.registry.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            fetch_registry("NCT03876145", client, None)
    assert calls["n"] == 3
