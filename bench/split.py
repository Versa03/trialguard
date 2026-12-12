"""Deterministic journal-stratified dev/holdout split over bench/gold_trials.csv."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

SPLIT_SEED = "trialguard-split-v1"
DEV_FRACTION = 0.4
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


def _seed_rank(nct_id: str) -> tuple[int, str]:
    digest = hashlib.sha256(f"{SPLIT_SEED}:{nct_id}".encode()).hexdigest()
    return int(digest, 16), nct_id


def assign_splits(rows: list[dict[str, str]], dev_fraction: float = DEV_FRACTION) -> list[dict[str, str]]:
    """Stratify by journal and send the lowest seeded hashes to dev (~40%)."""
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row.get("journal", ""), []).append(row)

    for group in groups.values():
        ordered = sorted(group, key=lambda row: _seed_rank(row["nct_id"]))
        n_dev = int(len(ordered) * dev_fraction + 0.5)
        for index, row in enumerate(ordered):
            row["split"] = "dev" if index < n_dev else "holdout"
    return rows


def split_hash(rows: list[dict[str, str]]) -> str:
    """SHA-256 over the sorted ``nct_id,split`` lines (the committed fingerprint)."""
    lines = "".join(
        f"{row['nct_id']},{row['split']}\n" for row in sorted(rows, key=lambda row: row["nct_id"])
    )
    return hashlib.sha256(lines.encode()).hexdigest()


def read_trials(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return rows, list(reader.fieldnames or TRIALS_HEADER)


def write_trials(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--dev-fraction", type=float, default=DEV_FRACTION)
    parser.add_argument("--dry-run", action="store_true", help="print the split without writing")
    args = parser.parse_args(argv)

    bench_dir: Path = args.bench_dir
    trials_path = bench_dir / "gold_trials.csv"
    rows, fieldnames = read_trials(trials_path)
    assign_splits(rows, args.dev_fraction)
    digest = split_hash(rows)

    if not args.dry_run:
        write_trials(trials_path, rows, fieldnames)
        (bench_dir / "split.sha256").write_text(digest + "\n", encoding="utf-8")

    for row in sorted(rows, key=lambda item: item["nct_id"]):
        print(f"{row['nct_id']}\t{row['split']}\t{row.get('journal', '')}")
    print(f"sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
