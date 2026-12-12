"""FR-1 identifier resolution and FR-2 ClinicalTrials.gov registry fetch."""

from __future__ import annotations

import json
import re
import time
from datetime import date

import httpx

from trialguard.models import DriftFlag, RegisteredOutcome, RegistryRecord, ResolvedIds

EUROPE_PMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EUROPE_PMC_DATALINKS = "https://www.ebi.ac.uk/europepmc/webservices/rest/MED/{pmid}/datalinks"
CTGOV_STUDIES = "https://clinicaltrials.gov/api/v2/studies"
USER_AGENT = "TrialGuard/0.1 (research tool)"
TIMEOUT = httpx.Timeout(60.0)
TRANSIENT_STATUSES = frozenset({502, 503, 504})
TRANSIENT_RETRY_DELAYS = (2.0, 5.0)
HEADERS = {"User-Agent": USER_AGENT}

_NCT_ID = re.compile(r"^NCT\d{8}$", re.IGNORECASE)
_NCT_IN_TEXT = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)
_ID_PREFIX = re.compile(r"(?i)^(pmcid|pmid|doi)\s*:?\s*(.+)$")
_PMC_ID = re.compile(r"(?i)^pmc[\s-]*(\d+)$")
_DOI = re.compile(r"10\.\d{4,9}/[^\s\"'\\]+")
_DOI_TRAILING = ".,;)"
_NCT_CUE = re.compile(
    r"(?i)(clinicaltrials\.gov|trial\s+registration|registered|registration|nct\s*(number|id)|identifier)"
)
_CLINICAL_TRIALS_CATEGORY = re.compile(r"(?i)clinical\s*trial")

# RESULT citations report the trial's own outcomes; DERIVED links are curator-added.
# BACKGROUND and unknown types never identify the results paper.
_REF_RANK = {"RESULT": 0, "DERIVED": 1}
_PROTOCOL_CITATION = re.compile(r"(?i)(protocol|rationale and design)")

_PRECISION_ORDER = {"year": 0, "month": 1, "day": 2}
_META_ATTR = "_tg_registry_meta"


class UnresolvedIdentifier(Exception):
    """The input cannot be linked to a ClinicalTrials.gov registration."""


def resolve(identifier: str, client: httpx.Client) -> ResolvedIds:
    value = identifier.strip()
    if not value:
        raise UnresolvedIdentifier(identifier)
    kind, normalized = _classify(value)
    if kind == "nct":
        if not _NCT_ID.match(normalized):
            raise UnresolvedIdentifier(identifier)
        return _resolve_nct(normalized, client)
    result = _europe_pmc_result(kind, normalized, client)
    pmid = str(result.get("pmid") or "") or None
    nct_id = _resolve_paper_nct(result, pmid, client)
    if not nct_id:
        raise UnresolvedIdentifier(identifier)
    return ResolvedIds(
        nct_id=nct_id,
        pmid=result.get("pmid"),
        pmcid=result.get("pmcid"),
        doi=result.get("doi"),
        publication_date=_publication_date(result),
    )


def parse_study(study_json: dict, publication_date: date | None) -> RegistryRecord:
    protocol = study_json.get("protocolSection") or {}
    identification = protocol.get("identificationModule") or {}
    nct_id = identification.get("nctId")
    if not nct_id:
        raise ValueError("study JSON has no protocolSection.identificationModule.nctId")
    status = protocol.get("statusModule") or {}
    first_posted, first_prec = _date_field(status.get("studyFirstPostDateStruct"))
    completion, completion_prec = _date_field(status.get("primaryCompletionDateStruct"))
    last_update, update_prec = _date_field(status.get("lastUpdatePostDateStruct"))
    results_first, _ = _date_field(status.get("resultsFirstPostDateStruct"))
    record = RegistryRecord(
        nct_id=nct_id,
        title=identification.get("briefTitle") or identification.get("officialTitle") or "",
        outcomes=_outcomes(protocol.get("outcomesModule") or {}),
        first_posted=first_posted,
        primary_completion=completion,
        last_update_posted=last_update,
        pmids=_reference_pmids(study_json),
    )
    # The model has no precision/results-first-posted fields; drift_flags reads this
    # stash so partial dates compare honestly and results posting is not an outcome edit.
    object.__setattr__(
        record,
        _META_ATTR,
        {
            "precisions": {
                "first_posted": first_prec,
                "primary_completion": completion_prec,
                "last_update_posted": update_prec,
            },
            "results_first_posted": results_first,
        },
    )
    return record.model_copy(update={"drift_flags": drift_flags(record, publication_date)})


def drift_flags(record: RegistryRecord, publication_date: date | None) -> tuple[DriftFlag, ...]:
    meta = getattr(record, _META_ATTR, None) or {}
    precisions = meta.get("precisions") or {}
    flags: list[DriftFlag] = []
    if (
        record.first_posted is not None
        and record.primary_completion is not None
        and _definitely_after(
            record.first_posted,
            precisions.get("first_posted") or "day",
            record.primary_completion,
            precisions.get("primary_completion") or "day",
        )
    ):
        flags.append(DriftFlag.REGISTERED_AFTER_COMPLETION)
    if (
        publication_date is not None
        and record.last_update_posted is not None
        and record.last_update_posted != meta.get("results_first_posted")
        and _definitely_after(
            record.last_update_posted,
            precisions.get("last_update_posted") or "day",
            publication_date,
            "day",
        )
    ):
        flags.append(DriftFlag.REGISTRY_UPDATED_AFTER_PUBLICATION)
    return tuple(flags)


def fetch_registry(nct_id: str, client: httpx.Client, publication_date: date | None) -> RegistryRecord:
    nct_id = nct_id.strip().upper()
    if not _NCT_ID.match(nct_id):
        raise UnresolvedIdentifier(nct_id)
    study = _get_study(
        client,
        nct_id,
        {"fields": "NCTId,BriefTitle,OfficialTitle,PrimaryOutcome,SecondaryOutcome,StatusModule,Reference"},
    )
    return parse_study(study, publication_date)


def _classify(value: str) -> tuple[str, str]:
    """Return (kind, normalized) with kind in {"nct", "pmid", "pmcid", "doi"}."""
    if value.upper().startswith("NCT"):
        return "nct", value.upper()
    prefix, rest = None, value
    match = _ID_PREFIX.match(value)
    if match:
        prefix, rest = match.group(1).lower(), match.group(2).strip()
    if prefix == "doi":
        return "doi", _normalize_doi(rest)
    pmc = _PMC_ID.match(rest)
    if prefix == "pmcid" or pmc:
        digits = pmc.group(1) if pmc else re.sub(r"(?i)^pmc[\s:]*", "", rest)
        if re.fullmatch(r"\d+", digits):
            return "pmcid", f"PMC{digits}"
    if prefix == "pmid":
        digits = re.sub(r"(?i)^pmid[\s:]*", "", rest)
        if re.fullmatch(r"\d+", digits):
            return "pmid", digits
    if re.fullmatch(r"\d+", rest):
        return "pmid", rest
    return "doi", _normalize_doi(value)


def _resolve_nct(nct_id: str, client: httpx.Client) -> ResolvedIds:
    study = _get_study(client, nct_id, {"fields": "NCTId,Reference"})
    pmid = _first_reference_pmid(study)
    if not pmid:
        raise UnresolvedIdentifier(nct_id)
    result = _europe_pmc_result("pmid", pmid, client)
    return ResolvedIds(
        nct_id=nct_id,
        pmid=result.get("pmid") or pmid,
        pmcid=result.get("pmcid"),
        doi=result.get("doi"),
        publication_date=_publication_date(result),
    )


def _resolve_paper_nct(result: dict, pmid: str | None, client: httpx.Client) -> str | None:
    """Paper -> NCT: CT.gov AREA[ReferencePMID], then Europe PMC datalinks, then a
    registration-cued NCT in the abstract."""
    if pmid:
        published, precision = _publication_date_precise(result)
        nct_id = _nct_for_pmid(pmid, client, published, precision)
        if nct_id:
            return nct_id
        datalink_ncts = _nct_from_datalinks(pmid, client)
    else:
        datalink_ncts = []
    cued, mentioned = _abstract_ncts(result)
    if datalink_ncts:
        if len(datalink_ncts) == 1:
            return datalink_ncts[0]
        disambiguated = [nct for nct in datalink_ncts if nct in cued]
        if len(disambiguated) == 1:
            return disambiguated[0]
        raise UnresolvedIdentifier(
            f"multiple ClinicalTrials.gov links for this paper: {', '.join(datalink_ncts)}"
        )
    if len(cued) == 1:
        return cued[0]
    if len(cued) > 1:
        raise UnresolvedIdentifier(f"multiple registration-cued NCT ids: {', '.join(cued)}")
    if len(mentioned) == 1:
        return mentioned[0]
    if mentioned:
        raise UnresolvedIdentifier(
            f"multiple NCT ids in abstract with no registration cue: {', '.join(mentioned)}"
        )
    return None


def _europe_pmc_result(kind: str, value: str, client: httpx.Client) -> dict:
    payload = _get_json(
        client,
        EUROPE_PMC_SEARCH,
        {"query": _europe_pmc_query(kind, value), "format": "json", "resultType": "core", "pageSize": 5},
    )
    results = (payload.get("resultList") or {}).get("result") or []
    for result in results:
        if _result_matches(result, kind, value):
            return result
    raise UnresolvedIdentifier(value)


def _europe_pmc_query(kind: str, value: str) -> str:
    if kind == "pmcid":
        return f"PMCID:{value}"
    if kind == "pmid":
        return f"EXT_ID:{value} AND SRC:MED"
    return f'DOI:"{value}"'


def _result_matches(result: dict, kind: str, value: str) -> bool:
    if kind == "doi":
        doi = result.get("doi")
        if not isinstance(doi, str):
            return False
        try:
            return _normalize_doi(doi).lower() == value.lower()
        except UnresolvedIdentifier:
            return False
    if kind == "pmid":
        return str(result.get("pmid") or "") == value
    pmcid = str(result.get("pmcid") or "").upper()
    if pmcid and not pmcid.startswith("PMC") and pmcid.isdigit():
        pmcid = f"PMC{pmcid}"
    return pmcid == value


def _normalize_doi(value: str) -> str:
    v = value.strip()
    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi:",
    ):
        if v.lower().startswith(prefix):
            v = v[len(prefix) :].strip()
            break
    v = v.strip().rstrip(_DOI_TRAILING).strip()
    if not _DOI.fullmatch(v):
        raise UnresolvedIdentifier(value)
    return v.lower()


def _nct_for_pmid(
    pmid: str,
    client: httpx.Client,
    published: date | None = None,
    precision: str | None = None,
) -> str | None:
    payload = _get_json(
        client,
        CTGOV_STUDIES,
        {"query.term": f"AREA[ReferencePMID]{pmid}", "fields": "NCTId,Reference,StatusModule", "pageSize": 50},
    )
    best: tuple[float, str] | None = None
    for study in payload.get("studies") or []:
        nct_id = _study_nct_id(study)
        if not nct_id:
            continue
        # A paper can only report a trial that was already registered when it was
        # published. Later trials cite it in their own references; they are excluded
        # here so their RESULT/DERIVED link cannot outrank the real registration.
        if _registered_after(study, published, precision):
            continue
        for ref in _references(study):
            if str(ref.get("pmid") or "") != str(pmid):
                continue
            priority = _ref_priority(ref)
            if priority is not None and (best is None or priority < best[0]):
                best = (priority, nct_id)
    return best[1] if best else None


def _registered_after(study: dict, published: date | None, precision: str | None) -> bool:
    """True only when the study certainly began after the paper was published.

    Every date the study has (first posted, start) must be after publication. A
    retrospectively registered trial (started before the paper, posted after it,
    like SIGNIFY) keeps its start date before publication and is not excluded.
    Missing dates are never evidence.
    """
    if published is None:
        return False
    status = (study.get("protocolSection") or {}).get("statusModule") or {}
    dates = [
        _parse_date_precise((status.get(field) or {}).get("date"))
        for field in ("studyFirstPostDateStruct", "startDateStruct")
    ]
    present = [(day, day_precision) for day, day_precision in dates if day is not None]
    return bool(present) and all(
        _definitely_after(day, day_precision or "day", published, precision or "day")
        for day, day_precision in present
    )


def _nct_from_datalinks(pmid: str, client: httpx.Client) -> list[str]:
    payload = _get_json(client, EUROPE_PMC_DATALINKS.format(pmid=pmid), {"format": "json"})
    ncts: list[str] = []
    for category in (payload.get("dataLinkList") or {}).get("Category") or []:
        if not _CLINICAL_TRIALS_CATEGORY.search(str(category.get("Name") or "")):
            continue
        for section in category.get("Section") or []:
            links = ((section.get("Linklist") or {}).get("Link")) or []
            for link in links:
                identifier = ((link.get("Target") or {}).get("Identifier") or {}).get("ID")
                if not isinstance(identifier, str):
                    continue
                nct = identifier.strip().upper()
                if not _NCT_ID.match(nct):
                    found = _nct_in_text(identifier)
                    nct = found if found else ""
                if nct and nct not in ncts:
                    ncts.append(nct)
    return ncts


def _abstract_ncts(result: dict) -> tuple[list[str], list[str]]:
    """(registration-cued NCT ids, all mentioned NCT ids), deduplicated in order."""
    text = result.get("abstractText") or ""
    cued: list[str] = []
    mentioned: list[str] = []
    for match in _NCT_IN_TEXT.finditer(text):
        nct = match.group(0).upper()
        if nct in mentioned:
            continue
        mentioned.append(nct)
        window = text[max(0, match.start() - 160) : match.end() + 60]
        if _NCT_CUE.search(window):
            cued.append(nct)
    return cued, mentioned


def _nct_in_text(text: str) -> str | None:
    match = _NCT_IN_TEXT.search(text)
    return match.group(0).upper() if match else None


def _references(study: dict) -> list[dict]:
    return ((study.get("protocolSection") or {}).get("referencesModule") or {}).get("references") or []


def _study_nct_id(study: dict) -> str | None:
    return ((study.get("protocolSection") or {}).get("identificationModule") or {}).get("nctId")


def _ref_priority(ref: dict) -> float | None:
    """Lower is better; None excludes BACKGROUND/unknown reference types."""
    rank = _REF_RANK.get(ref.get("type"))
    if rank is None:
        return None
    if _PROTOCOL_CITATION.search(ref.get("citation") or ""):
        rank += 0.5
    return float(rank)


def _first_reference_pmid(study: dict) -> str | None:
    best: tuple[float, str] | None = None
    for ref in _references(study):
        pmid = ref.get("pmid")
        priority = _ref_priority(ref)
        if pmid and priority is not None and (best is None or priority < best[0]):
            best = (priority, str(pmid))
    return best[1] if best else None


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


def _date_field(struct: object) -> tuple[date | None, str | None]:
    if not isinstance(struct, dict):
        return None, None
    return _parse_date_precise(struct.get("date"))


def _parse_date(value: object) -> date | None:
    return _parse_date_precise(value)[0]


def _parse_date_precise(value: object) -> tuple[date | None, str | None]:
    if not isinstance(value, str) or not value.strip():
        return None, None
    parts = value.strip().split("-")
    if len(parts) > 3 or any(not part.isdigit() for part in parts):
        return None, None
    precision = "year" if len(parts) == 1 else "month" if len(parts) == 2 else "day"
    try:
        parsed = date(
            int(parts[0]),
            int(parts[1]) if len(parts) > 1 else 1,
            int(parts[2]) if len(parts) > 2 else 1,
        )
    except ValueError:
        return None, None
    return parsed, precision


def _truncate(value: date, precision: str) -> date:
    if precision == "year":
        return date(value.year, 1, 1)
    if precision == "month":
        return date(value.year, value.month, 1)
    return value


def _definitely_after(a: date, a_precision: str, b: date, b_precision: str) -> bool:
    """True only when `a` is certainly after `b` at the coarser of the two precisions."""
    coarser = min((a_precision, b_precision), key=lambda p: _PRECISION_ORDER[p])
    return _truncate(a, coarser) > _truncate(b, coarser)


def _publication_date(result: dict) -> date | None:
    return _publication_date_precise(result)[0]


def _publication_date_precise(result: dict) -> tuple[date | None, str | None]:
    best: tuple[date, str] | None = None
    for key in ("electronicPublicationDate", "firstPublicationDate"):
        parsed, precision = _parse_date_precise(result.get(key))
        if parsed is not None and (best is None or parsed < best[0]):
            best = (parsed, precision or "day")
    if best is not None:
        return best
    pub_year = result.get("pubYear")
    if str(pub_year or "").isdigit():
        return date(int(pub_year), 1, 1), "year"
    return None, None


def _get_study(client: httpx.Client, nct_id: str, params: dict) -> dict:
    try:
        return _get_json(client, f"{CTGOV_STUDIES}/{nct_id}", params)
    except httpx.HTTPStatusError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            raise UnresolvedIdentifier(nct_id) from exc
        raise


def _get_once(client: httpx.Client, url: str, params: dict | None) -> httpx.Response:
    """GET with exactly one retry on timeout; a second timeout propagates."""
    try:
        return client.get(url, params=params, timeout=TIMEOUT, headers=HEADERS)
    except httpx.TimeoutException:
        return client.get(url, params=params, timeout=TIMEOUT, headers=HEADERS)


def _get_json(client: httpx.Client, url: str, params: dict | None = None) -> dict:
    response = _get_once(client, url, params)
    # Europe PMC and CT.gov answer brief overloads with 502/503/504; one such
    # reply should not fail the whole audit.
    for delay in TRANSIENT_RETRY_DELAYS:
        if response.status_code not in TRANSIENT_STATUSES:
            break
        time.sleep(delay)
        response = _get_once(client, url, params)
    if response.status_code != 200:
        raise httpx.HTTPStatusError(
            f"unexpected HTTP {response.status_code} from {url}",
            request=response.request,
            response=response,
        )
    try:
        return response.json()
    except json.JSONDecodeError as exc:
        raise httpx.DecodingError(f"non-JSON response from {url}", request=response.request) from exc
