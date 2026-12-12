"""Prefill the gold-set CSVs from ClinicalTrials.gov v2 and Europe PMC (no labels)."""

from __future__ import annotations

import argparse
import csv
import sys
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

SPLITS = ("dev", "holdout")
SOURCES = ("compare", "oa_fallback")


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
    response = client.get(
        EUROPEPMC_SEARCH_URL,
        params={"query": pmid, "format": "json", "resultType": "core"},
        headers={"User-Agent": UA},
        timeout=30.0,
    )
    response.raise_for_status()
    return parse_europepmc(response.json())


def _existing_ids(path: Path, column: str = "nct_id") -> set[str]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return {row[column] for row in csv.DictReader(handle) if row.get(column)}


def _append_rows(path: Path, header: list[str], rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, lineterminator="\n")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def prefill(
    nct_ids: list[str],
    *,
    split: str,
    source: str,
    bench_dir: Path,
    client: httpx.Client,
    fetch_study_fn=fetch_study,
    fetch_europepmc_fn=fetch_europepmc,
) -> list[str]:
    """Append blank-label rows for trials not already in either CSV; return what was added."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")

    trials_path = bench_dir / "gold_trials.csv"
    outcomes_path = bench_dir / "gold_outcomes.csv"
    seen = _existing_ids(trials_path) | _existing_ids(outcomes_path)

    added: list[str] = []
    for requested in nct_ids:
        nct_id = requested.strip().upper()
        if not nct_id or nct_id in seen:
            print(f"skip {nct_id or requested!r}: already present", file=sys.stderr)
            continue
        try:
            study = parse_ctgov_study(fetch_study_fn(client, nct_id))
        except Exception as exc:  # keep going; a single bad id should not abort the batch
            print(f"skip {nct_id}: CT.gov fetch failed: {exc}", file=sys.stderr)
            continue

        notes: list[str] = []
        resolved_pmid = study["pmid"]
        europe = {
            "pmid": "",
            "pmcid": "",
            "doi": "",
            "journal": "",
            "pub_date": "",
            "open_access": "0",
        }
        if resolved_pmid:
            try:
                europe = fetch_europepmc_fn(client, resolved_pmid)
                if not europe.get("pmid"):
                    notes.append("Europe PMC: no match")
            except Exception as exc:
                notes.append(f"Europe PMC fetch failed: {exc}")
        else:
            notes.append("no PMID in CT.gov references")

        trial_row = {
            "nct_id": nct_id,
            "pmid": europe.get("pmid") or resolved_pmid,
            "pmcid": europe["pmcid"],
            "doi": europe["doi"],
            "journal": europe["journal"],
            "pub_date": europe["pub_date"],
            "split": split,
            "open_access": europe["open_access"],
            "source": source,
            "gold_new_primary": "",
            "gold_new_secondary": "",
            "gold_discrepant": "",
            "notes": "; ".join(notes),
        }
        outcome_rows = [
            {
                "nct_id": nct_id,
                "registered_id": outcome["registered_id"],
                "role": outcome["role"],
                "registered_measure": outcome["measure"],
                "registered_time_frame": outcome["time_frame"],
                "gold_category": "",
                "notes": "",
            }
            for outcome in study["outcomes"]
        ]

        _append_rows(trials_path, TRIALS_HEADER, [trial_row])
        _append_rows(outcomes_path, OUTCOMES_HEADER, outcome_rows)
        seen.add(nct_id)
        added.append(nct_id)
        print(f"added {nct_id}: {len(outcome_rows)} registered outcomes")
    return added


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nct_ids", nargs="+", metavar="NCT")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--source", choices=SOURCES, default="compare")
    parser.add_argument("--bench-dir", type=Path, default=Path(__file__).resolve().parent)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    bench_dir: Path = args.bench_dir
    bench_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client() as client:
        added = prefill(
            args.nct_ids,
            split=args.split,
            source=args.source,
            bench_dir=bench_dir,
            client=client,
        )
    print(f"{len(added)} trial(s) added")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
