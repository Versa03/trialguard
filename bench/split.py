"""Deterministic journal-stratified dev/holdout split over bench/gold_trials.csv."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import re
import sys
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


def _journal_rank(journal: str) -> int:
    return int(hashlib.sha256(f"{SPLIT_SEED}:{journal}".encode()).hexdigest(), 16)


def normalize_journal(value: str | None) -> str:
    """Casefold and strip punctuation so "The Lancet" and "the lancet." stratify together."""
    text = re.sub(r"[^\w\s]", " ", (value or "").casefold())
    return re.sub(r"\s+", " ", text).strip()


def largest_remainder(
    sizes: list[int], target: int, ranks: list[int], dev_fraction: float = DEV_FRACTION
) -> list[int]:
    """Apportion ``target`` dev slots across strata.

    Floors first, give every stratum with >= 2 trials one dev trial, then hand the
    remaining slots to the largest fractional parts (seeded tie-break). If the minimum
    guarantees exceed the target, they win: an unsplittable stratum still gets a dev trial.
    """
    count = len(sizes)
    ideals = [dev_fraction * size for size in sizes]
    allocation = [math.floor(ideal) for ideal in ideals]
    for index, size in enumerate(sizes):
        if size >= 2 and allocation[index] < 1:
            allocation[index] = 1
        allocation[index] = min(allocation[index], size)

    # Remaining deficit after the minimum bump, not the raw fractional part: a stratum
    # already pushed from 0 to 1 must not then win a second slot ahead of an empty one.
    deficit = [ideals[index] - allocation[index] for index in range(count)]
    order = sorted(range(count), key=lambda index: (-deficit[index], ranks[index]))

    remainder = target - sum(allocation)
    while remainder > 0:
        progressed = False
        for index in order:
            if remainder <= 0:
                break
            if allocation[index] < sizes[index]:
                allocation[index] += 1
                remainder -= 1
                progressed = True
        if not progressed:
            break

    while remainder < 0:
        progressed = False
        for index in reversed(order):
            if remainder >= 0:
                break
            floor = 1 if sizes[index] >= 2 else 0
            if allocation[index] > floor:
                allocation[index] -= 1
                remainder += 1
                progressed = True
        if not progressed:
            break

    return allocation


def assign_splits(
    rows: list[dict[str, str]], dev_fraction: float = DEV_FRACTION
) -> list[dict[str, str]]:
    """Stratify by normalised journal and apportion the global dev share exactly."""
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(normalize_journal(row.get("journal", "")), []).append(row)

    journals = sorted(groups)
    sizes = [len(groups[journal]) for journal in journals]
    for journal in journals:
        groups[journal].sort(key=lambda row: _seed_rank(row["nct_id"]))

    target = math.floor(dev_fraction * len(rows) + 0.5)
    allocation = largest_remainder(
        sizes, target, [_journal_rank(journal) for journal in journals], dev_fraction
    )

    for journal, n_dev in zip(journals, allocation):
        for index, row in enumerate(groups[journal]):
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
    parser.add_argument(
        "--force", action="store_true", help="regenerate an existing split.sha256"
    )
    args = parser.parse_args(argv)

    bench_dir: Path = args.bench_dir
    trials_path = bench_dir / "gold_trials.csv"
    sha_path = bench_dir / "split.sha256"
    if sha_path.exists() and not args.force and not args.dry_run:
        print(
            f"{sha_path} already exists; the split is frozen. Pass --force to regenerate.",
            file=sys.stderr,
        )
        return 2

    rows, fieldnames = read_trials(trials_path)
    assign_splits(rows, args.dev_fraction)
    digest = split_hash(rows)

    if not args.dry_run:
        write_trials(trials_path, rows, fieldnames)
        sha_path.write_text(digest + "\n", encoding="utf-8")

    for row in sorted(rows, key=lambda item: item["nct_id"]):
        print(f"{row['nct_id']}\t{row['split']}\t{row.get('journal', '')}")
    print(f"sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
