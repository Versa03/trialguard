"""Download COMPare's public master sheet and per-trial assessment sheets.

The master sheet is a Google Sheets JSON callback (a ``Tabletop.singleton.loadSheet``
call). Each row's ``linktoassessment`` points at a per-trial assessment sheet; export
that sheet as CSV. Downloads are idempotent: existing files are kept unless
``--refresh`` is passed, and anything that cannot be downloaded is recorded in
``unavailable.json`` instead of failing the run.

Data: COMPare (compare-trials.org), Goldacre B. et al., Trials 2019;20:118,
from ebmdatalab/compare-trials.org.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

MASTER_URL = (
    "https://raw.githubusercontent.com/ebmdatalab/compare-trials.org/master/"
    "data/1EgNcKJ_p4v7P0JNq5GSElKGvDX88z8QZN52n8C-yQAc-od6.js"
)
SHEET_EXPORT_URL = "https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"
TOOL_UA = "TrialGuard/0.1 (research tool)"
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
TIMEOUT = 60.0
SHEET_DIR = "sheets"
UNAVAILABLE_NAME = "unavailable.json"

# Columns the importer reads, in source order.
MASTER_COLUMNS = (
    "studyid",
    "journalname",
    "trialtitle",
    "publicationdate",
    "linktoonlinetrialreport",
    "linktoonlinereistryentryfortrial",
    "linktoassessment",
)

_SHEET_ID = re.compile(r"/spreadsheets/d/([A-Za-z0-9_-]+)")
_GID = re.compile(r"[#&?]gid=(\d+)")
# COMPare's master sheet sometimes links a sheet via drive.google.com/open?id=...
# The same id is publicly exportable through the /spreadsheets/d/<id>/export path.
_OPEN_ID = re.compile(r"[?&]id=([A-Za-z0-9_-]{20,})")


@dataclass
class FetchReport:
    downloaded: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    unavailable: dict[str, dict[str, str]] = field(default_factory=dict)


def _cell(entry: dict[str, Any], column: str) -> str:
    value = entry.get(f"gsx${column}") or {}
    return str(value.get("$t") or "").strip()


def parse_master(raw: str | dict[str, Any]) -> list[dict[str, str]]:
    """Parse the master sheet payload into plain column dicts.

    Accepts the raw JSON callback text as well as the already-parsed payload.
    """
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("empty master sheet")
        if not text.startswith("{"):
            start, end = text.find("("), text.rfind(")")
            if start == -1 or end <= start:
                raise ValueError("master sheet is not a JSON callback")
            text = text[start + 1 : end]
        payload = json.loads(text)
    else:
        payload = raw
    entries = ((payload.get("feed") or {}).get("entry")) or []
    return [{column: _cell(entry, column) for column in MASTER_COLUMNS} for entry in entries]


def sheet_target(link: str) -> tuple[str, str] | None:
    """Return (spreadsheet id, gid) for a Google Sheets link, else None.

    Most links carry a ``/spreadsheets/d/<id>`` path. The rest use a Drive
    ``open?id=<id>`` form; the same id exports as CSV with gid 0.
    """
    match = _SHEET_ID.search(link or "")
    if match:
        gid = _GID.search(link or "")
        return match.group(1), gid.group(1) if gid else "0"
    match = _OPEN_ID.search(link or "")
    if match:
        return match.group(1), "0"
    return None


def sheet_filename(study_id: str) -> str:
    """COMPare's zero-padded file name: study 1 -> 01.csv, 19A -> 19A.csv."""
    study = study_id.strip()
    if re.fullmatch(r"\d+", study):
        return f"{int(study):02d}.csv"
    return f"{study}.csv"


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    # newline="" keeps the server's line endings (Google exports CRLF); the default
    # text-mode translation would turn CRLF into CRCRLF on Windows.
    with temp.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    temp.replace(path)


def fetch_master(client: httpx.Client) -> str:
    response = client.get(MASTER_URL, headers={"User-Agent": TOOL_UA}, timeout=TIMEOUT)
    response.raise_for_status()
    return response.text


def fetch_sheet(client: httpx.Client, sheet_id: str, gid: str) -> str:
    response = client.get(
        SHEET_EXPORT_URL.format(sheet_id=sheet_id, gid=gid),
        headers={"User-Agent": BROWSER_UA},
        timeout=TIMEOUT,
        follow_redirects=True,
    )
    response.raise_for_status()
    return response.text


def _load_unavailable(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {str(key): dict(value) for key, value in data.items() if isinstance(value, dict)}


def _reason(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        return f"http_{exc.response.status_code}"
    return f"error:{type(exc).__name__}"


def fetch_compare(
    compare_dir: Path,
    client: httpx.Client,
    *,
    refresh: bool = False,
    fetch_master_fn=fetch_master,
    fetch_sheet_fn=fetch_sheet,
) -> FetchReport:
    """Download the master sheet and every reachable assessment sheet.

    Idempotent: files that already exist are left alone unless ``refresh`` is set.
    Unreachable sheets are recorded in ``unavailable.json`` with the HTTP status.
    """
    compare_dir = Path(compare_dir)
    sheets_dir = compare_dir / SHEET_DIR
    master_path = compare_dir / "master.json"
    unavailable_path = compare_dir / UNAVAILABLE_NAME
    report = FetchReport()

    if refresh or not master_path.exists():
        text = fetch_master_fn(client)
        entries = parse_master(text)
        _write_atomic(
            master_path,
            json.dumps(_scrub_contact_fields(json.loads(_wrap(text))), indent=1) + "\n",
        )
    else:
        entries = parse_master(json.loads(master_path.read_text(encoding="utf-8")))

    report.unavailable = {} if refresh else _load_unavailable(unavailable_path)

    for entry in entries:
        study = entry["studyid"]
        if not study:
            continue
        path = sheets_dir / sheet_filename(study)
        if path.exists() and not refresh:
            report.skipped.append(study)
            report.unavailable.pop(study, None)
            continue
        target = sheet_target(entry["linktoassessment"])
        if not refresh and study in report.unavailable:
            # A recorded private/401 sheet is not retried until --refresh. A former
            # no_link becomes a target now that Drive open?id=<id> links export, so
            # retry those.
            previous = report.unavailable[study].get("reason")
            if not (previous == "no_link" and target is not None):
                report.skipped.append(study)
                continue
        if target is None:
            report.unavailable[study] = {
                "reason": "no_link",
                "link": entry["linktoassessment"],
            }
            continue
        try:
            text = fetch_sheet_fn(client, *target)
        except Exception as exc:  # a private sheet must not abort the whole download
            report.unavailable[study] = {
                "reason": _reason(exc),
                "link": entry["linktoassessment"],
            }
            continue
        _write_atomic(path, text)
        report.unavailable.pop(study, None)
        report.downloaded.append(study)

    _write_atomic(
        unavailable_path,
        json.dumps(dict(sorted(report.unavailable.items())), indent=1) + "\n",
    )
    return report


def _wrap(raw: str) -> str:
    """The JSON inside the callback, so master.json is valid JSON."""
    text = raw.strip()
    if text.startswith("{"):
        return text
    start, end = text.find("("), text.rfind(")")
    if start == -1 or end <= start:
        raise ValueError("master sheet is not a JSON callback")
    return text[start + 1 : end]


_CONTACT_KEYS = frozenset({"author", "email"})
_AUTHUSER_PARAM = re.compile(r"authuser=[^&\s\"]*&?")


def _scrub_contact_fields(node: Any) -> Any:
    """Drop feed metadata that identifies a person (author name, email address).

    Google Docs links also carry the viewer's account as ``authuser=<email>``;
    that parameter is stripped from every string.

    The sheet's ``feed.author`` block carries the owner's Google account; none of
    it is assessment data, so a saved master.json must never contain it.
    """
    if isinstance(node, dict):
        return {
            key: _scrub_contact_fields(value)
            for key, value in node.items()
            if key.lower() not in _CONTACT_KEYS
        }
    if isinstance(node, list):
        return [_scrub_contact_fields(value) for value in node]
    if isinstance(node, str):
        return _AUTHUSER_PARAM.sub("", node)
    return node


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare-dir", type=Path, default=Path(__file__).resolve().parent / "compare"
    )
    parser.add_argument("--refresh", action="store_true", help="re-download existing files")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with httpx.Client() as client:
        report = fetch_compare(args.compare_dir, client, refresh=args.refresh)
    print(
        f"downloaded {len(report.downloaded)}, kept {len(report.skipped)}, "
        f"unavailable {len(report.unavailable)}"
    )
    for study, info in sorted(report.unavailable.items()):
        print(f"  {study}: {info['reason']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
