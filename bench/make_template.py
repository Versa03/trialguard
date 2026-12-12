"""Prefill the gold-set CSVs from ClinicalTrials.gov v2 and Europe PMC (no labels)."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

UA = "TrialGuard/0.1 (research tool)"
CTGOV_STUDY_URL = "https://clinicaltrials.gov/api/v2/studies/{nct_id}"
EUROPEPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

TRIALS_HEADER = [
    "nct_id",
    "pmid",
    "pmcid",
    "doi",
    "audit_nct",
    "journal",
    "pub_date",
    "split",
    "open_access",
    "source",
    "gold_new_primary",
    "gold_new_secondary",
    "gold_discrepant",
    "notes",
]
OUTCOMES_HEADER = [
    "nct_id",
    "registered_id",
    "role",
    "registered_measure",
    "registered_time_frame",
    "gold_category",
    "notes",
]

SOURCES = ("compare", "oa_fallback")


@dataclass
class PrefillReport:
    added: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def parse_ctgov_study(study: dict[str, Any]) -> dict[str, Any]:
    """Extract NCT id, the best RESULT PMID and registered outcomes in CT.gov order."""
    protocol = study.get("protocolSection") or {}
    identification = protocol.get("identificationModule") or {}
    outcomes_module = protocol.get("outcomesModule") or {}

    outcomes: list[dict[str, str]] = []
    for prefix, role, key in (
        ("P", "primary", "primaryOutcomes"),
        ("S", "secondary", "secondaryOutcomes"),
    ):
        for index, outcome in enumerate(outcomes_module.get(key) or [], start=1):
            outcomes.append(
                {
                    "registered_id": f"{prefix}{index}",
                    "role": role,
                    "measure": _text(outcome.get("measure")),
                    "time_frame": _text(outcome.get("timeFrame")),
                    "description": _text(outcome.get("description")),
                }
            )

    references = (protocol.get("referencesModule") or {}).get("references") or []
    result_refs = [
        ref
        for ref in references
        if _text(ref.get("type")).upper() == "RESULT" and _text(ref.get("pmid"))
    ]
    any_refs = [ref for ref in references if _text(ref.get("pmid"))]
    pmid = ""
    if result_refs:
        pmid = _text(result_refs[0]["pmid"])
    elif any_refs:
        pmid = _text(any_refs[0]["pmid"])

    return {
        "nct_id": _text(identification.get("nctId")),
        "pmid": pmid,
        "outcomes": outcomes,
    }


def parse_europepmc(payload: dict[str, Any]) -> dict[str, str]:
    """Read PMID/PMCID/DOI/journal/pub date/open-access from a core search result."""
    results = (payload.get("resultList") or {}).get("result") or []
    if not results:
        return {
            "pmid": "",
            "pmcid": "",
            "doi": "",
            "journal": "",
            "pub_date": "",
            "open_access": "0",
        }
    result = results[0]
    journal_info = result.get("journalInfo") or {}
    journal = (journal_info.get("journal") or {}).get("title") or result.get("journalTitle")
    pub_date = result.get("firstPublicationDate") or result.get("pubYear")
    return {
        "pmid": _text(result.get("pmid")),
        "pmcid": _text(result.get("pmcid")),
        "doi": _text(result.get("doi")),
        "journal": _text(journal),
        "pub_date": _text(pub_date),
        "open_access": "1" if _text(result.get("isOpenAccess")).upper() == "Y" else "0",
    }


def fetch_study(client: httpx.Client, nct_id: str) -> dict[str, Any]:
    response = client.get(
        CTGOV_STUDY_URL.format(nct_id=nct_id),
        headers={"User-Agent": UA},
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()


def fetch_europepmc(client: httpx.Client, pmid: str) -> dict[str, str]:
    """Exact MED-record lookup; never accept a fuzzy hit for a different PMID."""
    response = client.get(
        EUROPEPMC_SEARCH_URL,
        params={"query": f"EXT_ID:{pmid} AND SRC:MED", "format": "json", "resultType": "core"},
        headers={"User-Agent": UA},
        timeout=30.0,
    )
    response.raise_for_status()
    parsed = parse_europepmc(response.json())
    if parsed["pmid"] != pmid:
        raise LookupError(f"Europe PMC returned pmid {parsed['pmid']!r} for {pmid!r}")
    return parsed


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _write_rows(path: Path, header: list[str], rows: list[dict[str, str]]) -> Path:
    """Write a temp file and return it; the caller replaces both CSVs together."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return temp


def prefill(
    nct_ids: list[str],
    *,
    source: str,
    bench_dir: Path,
    client: httpx.Client,
    fetch_study_fn=fetch_study,
    fetch_europepmc_fn=fetch_europepmc,
) -> PrefillReport:
    """Append blank-label rows for trials not already present; never write partial rows."""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")

    trials_path = bench_dir / "gold_trials.csv"
    outcomes_path = bench_dir / "gold_outcomes.csv"
    trial_rows = _read_rows(trials_path)
    outcome_rows = _read_rows(outcomes_path)
    seen = {row["nct_id"] for row in trial_rows + outcome_rows if row.get("nct_id")}

    report = PrefillReport()
    for requested in nct_ids:
        nct_id = requested.strip().upper()
        if not nct_id or nct_id in seen:
            print(f"skip {nct_id or requested!r}: already present", file=sys.stderr)
            continue
        try:
            study = parse_ctgov_study(fetch_study_fn(client, nct_id))
        except Exception as exc:
            report.failed.append((nct_id, f"CT.gov fetch failed: {exc}"))
            print(f"skip {nct_id}: CT.gov fetch failed: {exc}", file=sys.stderr)
            continue

        if not study["pmid"]:
            report.failed.append((nct_id, "no PMID in CT.gov references"))
            print(f"skip {nct_id}: no PMID in CT.gov references", file=sys.stderr)
            continue
        try:
            europe = fetch_europepmc_fn(client, study["pmid"])
        except Exception as exc:
            report.failed.append((nct_id, f"Europe PMC fetch failed: {exc}"))
            print(f"skip {nct_id}: Europe PMC fetch failed: {exc}", file=sys.stderr)
            continue
        if not europe.get("pmid"):
            report.failed.append((nct_id, "Europe PMC: no match"))
            print(f"skip {nct_id}: Europe PMC: no match", file=sys.stderr)
            continue

        new_trial = {
            "nct_id": nct_id,
            "pmid": europe["pmid"],
            "pmcid": europe["pmcid"],
            "doi": europe["doi"],
            "audit_nct": "",
            "journal": europe["journal"],
            "pub_date": europe["pub_date"],
            "split": "",
            "open_access": europe["open_access"],
            "source": source,
            "gold_new_primary": "",
            "gold_new_secondary": "",
            "gold_discrepant": "",
            "notes": "",
        }
        new_outcomes = [
            {
                "nct_id": nct_id,
                "registered_id": outcome["registered_id"],
                "role": outcome["role"],
                "registered_measure": outcome["measure"],
                "registered_time_frame": outcome["time_frame"],
                "gold_category": "",
                "notes": outcome["description"],
            }
            for outcome in study["outcomes"]
        ]

        trial_temp = _write_rows(trials_path, TRIALS_HEADER, trial_rows + [new_trial])
        outcome_temp = _write_rows(outcomes_path, OUTCOMES_HEADER, outcome_rows + new_outcomes)
        trial_temp.replace(trials_path)
        outcome_temp.replace(outcomes_path)
        trial_rows.append(new_trial)
        outcome_rows.extend(new_outcomes)
        seen.add(nct_id)
        report.added.append(nct_id)
        print(f"added {nct_id}: {len(new_outcomes)} registered outcomes")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nct_ids", nargs="+", metavar="NCT")
    parser.add_argument("--source", choices=SOURCES, default="compare")
    parser.add_argument("--bench-dir", type=Path, default=Path(__file__).resolve().parent)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    bench_dir: Path = args.bench_dir
    bench_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client() as client:
        report = prefill(
            args.nct_ids,
            source=args.source,
            bench_dir=bench_dir,
            client=client,
        )
    print(f"{len(report.added)} trial(s) added")
    if report.failed:
        print(f"{len(report.failed)} trial(s) failed:", file=sys.stderr)
        for nct_id, reason in report.failed:
            print(f"  {nct_id}: {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
