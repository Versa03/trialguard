"""FR-1 identifier resolution and FR-2 ClinicalTrials.gov registry fetch."""

from __future__ import annotations

import re
from datetime import date

import httpx

from trialguard.models import DriftFlag, RegisteredOutcome, RegistryRecord, ResolvedIds

EUROPE_PMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
CTGOV_STUDIES = "https://clinicaltrials.gov/api/v2/studies"
USER_AGENT = "TrialGuard/0.1 (research tool)"
TIMEOUT = httpx.Timeout(20.0)
HEADERS = {"User-Agent": USER_AGENT}

_NCT_ID = re.compile(r"^NCT\d{8}$", re.IGNORECASE)
_NCT_IN_TEXT = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)
_PMCID = re.compile(r"^PMC\d+$", re.IGNORECASE)
_PMID = re.compile(r"^\d+$")


class UnresolvedIdentifier(Exception):
    """The input cannot be linked to a ClinicalTrials.gov registration."""


def resolve(identifier: str, client: httpx.Client) -> ResolvedIds:
    value = identifier.strip()
    if not value:
        raise UnresolvedIdentifier(identifier)
    if value.upper().startswith("NCT"):
        if not _NCT_ID.match(value):
            raise UnresolvedIdentifier(identifier)
        return _resolve_nct(value.upper(), client)
    result = _europe_pmc_result(value, client)
    nct_id = _nct_from_result(result) or _nct_for_pmid(result.get("pmid"), client)
    if not nct_id:
        raise UnresolvedIdentifier(identifier)
    return ResolvedIds(
        nct_id=nct_id,
        pmid=result.get("pmid"),
        pmcid=result.get("pmcid"),
        doi=result.get("doi"),
        publication_date=_parse_date(result.get("firstPublicationDate")),
    )


def parse_study(study_json: dict, publication_date: date | None) -> RegistryRecord:
    protocol = study_json.get("protocolSection") or {}
    identification = protocol.get("identificationModule") or {}
    nct_id = identification.get("nctId")
    if not nct_id:
        raise ValueError("study JSON has no protocolSection.identificationModule.nctId")
    status = protocol.get("statusModule") or {}
    record = RegistryRecord(
        nct_id=nct_id,
        title=identification.get("briefTitle") or identification.get("officialTitle") or "",
        outcomes=_outcomes(protocol.get("outcomesModule") or {}),
        first_posted=_date_field(status.get("studyFirstPostDateStruct")),
        primary_completion=_date_field(status.get("primaryCompletionDateStruct")),
        last_update_posted=_date_field(status.get("lastUpdatePostDateStruct")),
        pmids=_reference_pmids(study_json),
    )
    return record.model_copy(update={"drift_flags": drift_flags(record, publication_date)})


def drift_flags(record: RegistryRecord, publication_date: date | None) -> tuple[DriftFlag, ...]:
    flags: list[DriftFlag] = []
    if (
        record.first_posted is not None
        and record.primary_completion is not None
        and record.first_posted > record.primary_completion
    ):
        flags.append(DriftFlag.REGISTERED_AFTER_COMPLETION)
    if (
        publication_date is not None
        and record.last_update_posted is not None
        and record.last_update_posted > publication_date
    ):
        flags.append(DriftFlag.REGISTRY_UPDATED_AFTER_PUBLICATION)
    return tuple(flags)


def fetch_registry(nct_id: str, client: httpx.Client, publication_date: date | None) -> RegistryRecord:
    study = _get_json(
        client,
        f"{CTGOV_STUDIES}/{nct_id}",
        {"fields": "NCTId,BriefTitle,PrimaryOutcome,SecondaryOutcome,StatusModule,Reference"},
    )
    return parse_study(study, publication_date)


def _resolve_nct(nct_id: str, client: httpx.Client) -> ResolvedIds:
    study = _get_json(client, f"{CTGOV_STUDIES}/{nct_id}", {"fields": "NCTId,Reference"})
    pmid = _first_reference_pmid(study)
    if not pmid:
        raise UnresolvedIdentifier(nct_id)
    result = _europe_pmc_result(pmid, client)
    return ResolvedIds(
        nct_id=nct_id,
        pmid=result.get("pmid") or pmid,
        pmcid=result.get("pmcid"),
        doi=result.get("doi"),
        publication_date=_parse_date(result.get("firstPublicationDate")),
    )


def _europe_pmc_result(value: str, client: httpx.Client) -> dict:
    query = _europe_pmc_query(value)
    payload = _get_json(
        client,
        EUROPE_PMC_SEARCH,
        {"query": query, "format": "json", "resultType": "core", "pageSize": 5},
    )
    results = (payload.get("resultList") or {}).get("result") or []
    if not results:
        raise UnresolvedIdentifier(value)
    if query.startswith("DOI:"):
        doi = _normalize_doi(value).lower()
        exact = [r for r in results if (r.get("doi") or "").lower() == doi]
        if exact:
            return exact[0]
    return results[0]


def _europe_pmc_query(value: str) -> str:
    if _PMCID.match(value):
        return f"PMCID:{value.upper()}"
    if _PMID.match(value):
        return f"EXT_ID:{value} AND SRC:MED"
    return f'DOI:"{_normalize_doi(value)}"'


def _normalize_doi(value: str) -> str:
    for prefix in ("https://doi.org/", "http://doi.org/", "http://dx.doi.org/", "doi:"):
        if value.lower().startswith(prefix):
            return value[len(prefix) :]
    return value


def _nct_from_result(result: dict) -> str | None:
    for key in ("clinicalTrialNumbers", "clinicalTrials"):
        value = result.get(key)
        items = value if isinstance(value, list) else [value]
        for item in items:
            found = _nct_in_text(item) if isinstance(item, str) else None
            if found:
                return found
    return _nct_in_text(result.get("abstractText") or "")


def _nct_in_text(text: str) -> str | None:
    match = _NCT_IN_TEXT.search(text)
    return match.group(0).upper() if match else None


def _nct_for_pmid(pmid: str | None, client: httpx.Client) -> str | None:
    if not pmid:
        return None
    payload = _get_json(
        client,
        CTGOV_STUDIES,
        {"query.term": f"AREA[ReferencePMID]{pmid}", "fields": "NCTId,Reference", "pageSize": 10},
    )
    fallback: str | None = None
    for study in payload.get("studies") or []:
        nct_id = ((study.get("protocolSection") or {}).get("identificationModule") or {}).get("nctId")
        if not nct_id:
            continue
        if any(ref.get("pmid") == pmid and ref.get("type") == "RESULT" for ref in _references(study)):
            return nct_id
        fallback = fallback or nct_id
    return fallback


def _references(study: dict) -> list[dict]:
    return ((study.get("protocolSection") or {}).get("referencesModule") or {}).get("references") or []


def _first_reference_pmid(study: dict) -> str | None:
    references = [ref for ref in _references(study) if ref.get("pmid")]
    if not references:
        return None
    preferred = next((ref for ref in references if ref.get("type") == "RESULT"), references[0])
    return str(preferred["pmid"])


def _reference_pmids(study: dict) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for ref in _references(study):
        pmid = ref.get("pmid")
        if pmid:
            seen.setdefault(str(pmid), None)
    return tuple(seen)


def _outcomes(module: dict) -> tuple[RegisteredOutcome, ...]:
    outcomes: list[RegisteredOutcome] = []
    for key, prefix, role in (
        ("primaryOutcomes", "P", "primary"),
        ("secondaryOutcomes", "S", "secondary"),
    ):
        for index, item in enumerate(module.get(key) or [], start=1):
            outcomes.append(
                RegisteredOutcome(
                    id=f"{prefix}{index}",
                    role=role,
                    measure=item.get("measure") or "",
                    description=item.get("description") or "",
                    time_frame=item.get("timeFrame") or "",
                )
            )
    return tuple(outcomes)


def _date_field(struct: object) -> date | None:
    if not isinstance(struct, dict):
        return None
    return _parse_date(struct.get("date"))


def _parse_date(value: object) -> date | None:
    if not isinstance(value, str) or not value.strip():
        return None
    parts = value.strip().split("-")
    try:
        return date(int(parts[0]), int(parts[1]) if len(parts) > 1 else 1, int(parts[2]) if len(parts) > 2 else 1)
    except (ValueError, IndexError):
        return None


def _get_json(client: httpx.Client, url: str, params: dict | None = None) -> dict:
    response = client.get(url, params=params, timeout=TIMEOUT, headers=HEADERS)
    if response.status_code != 200:
        raise httpx.HTTPStatusError(
            f"unexpected HTTP {response.status_code} from {url}",
            request=response.request,
            response=response,
        )
    return response.json()
