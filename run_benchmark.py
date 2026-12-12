"""Reproducible TrialGuard benchmark: outcome F1, count MAE, MCC/balanced accuracy, stability, cost."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from bench.split import split_hash as recompute_split_hash
from trialguard import metrics

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ROOT / "bench"
PAPERS_DIR = ROOT / "data" / "papers"

DRIFT_AFTER_PUBLICATION = "REGISTRY_UPDATED_AFTER_PUBLICATION"
NEW_CATEGORIES = ("NEW_PRIMARY", "NEW_SECONDARY")
# COMPare records whether an outcome was reported at all, not how it was reported.
# A coarse trial collapses every "reported, but ..." verdict to REPORTED.
COARSE_SOURCE = "compare"
COARSE_FROM_FINE = frozenset(
    {
        "MATCHED_EXACT",
        "TIMEPOINT_CHANGED",
        "METRIC_CHANGED",
        "PRIMARY_DEMOTED",
        "SECONDARY_PROMOTED",
    }
)
# The gold labels have no class for "reported only as a baseline characteristic". It is not a reported outcome,
# so it is scored as it was before the status existed and benchmark numbers stay comparable across commits.
# An arm of a measure whose sibling arm is matched is reported (the paper gives one report for all arms), so it is
# scored as a match, which a coarse COMPare trial then collapses to REPORTED through COARSE_FROM_FINE.
SCORED_AS = {"BASELINE_CHARACTERISTIC": "MISSING_SECONDARY", "REPORTED_FOR_ALL_ARMS": "MATCHED_EXACT"}
HOLDOUT_LOCK_NAME = "HOLDOUT_LOCK"
LOCK_SLOTS = ("trialguard", "baseline")
MIN_HOLDOUT_N = 12
MIN_CI_N = 30
PRIMARY_ONLY_CATEGORIES = frozenset({"PRIMARY_DEMOTED", "MISSING_PRIMARY"})
SECONDARY_ONLY_CATEGORIES = frozenset({"SECONDARY_PROMOTED", "MISSING_SECONDARY"})

TRIALS_COLUMNS = {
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
}
OUTCOMES_COLUMNS = {
    "nct_id",
    "registered_id",
    "role",
    "registered_measure",
    "registered_time_frame",
    "gold_category",
    "notes",
}


class BenchmarkRefused(RuntimeError):
    """A run was refused because it would produce a misleading number."""


class HoldoutLocked(BenchmarkRefused):
    """The holdout split has already been run (or the split fingerprint is wrong)."""


class GoldValidationError(BenchmarkRefused):
    """A gold row violates the label schema."""


class EmptyBenchmarkError(BenchmarkRefused):
    """No trial was selected, or none produced a usable result."""


@dataclass
class Config:
    split: str = "dev"
    oa_only: bool = False
    full_text: bool = False
    runs: int = 1
    baseline: bool = False
    max_usd: float | None = None
    plan_only: bool = False
    out: Path | None = None
    force_holdout: bool = False
    bench_dir: Path = BENCH_DIR
    papers_dir: Path = PAPERS_DIR
    argv: tuple[str, ...] = field(default_factory=tuple)


def _label(value: Any) -> str:
    return str(getattr(value, "value", value))


def _coarse_category(category: str) -> str:
    """Collapse a fine registered-outcome verdict to COMPare's reported/not-reported."""
    return "REPORTED" if category in COARSE_FROM_FINE else category


def _read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    """Read a CSV and stamp each row with its 1-based file line (header is line 1)."""
    if not path.exists():
        raise FileNotFoundError(f"missing gold file: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        rows: list[dict[str, str]] = []
        for line_number, row in enumerate(reader, start=2):
            row["_line"] = str(line_number)
            rows.append(row)
        return rows


def _pdf_path(trial: dict[str, str], config: Config) -> Path:
    return config.papers_dir / f"{trial['nct_id']}.pdf"


def _text_source(trial: dict[str, str], config: Config) -> str:
    """The one source rule shared by the plan line and the actual run.

    Open-access text wins over a local PDF: a trial that is open access may still
    have a wrong local PDF (NCT01673867's is a supplement), and the PDF must never
    replace available OA text. A local PDF is used only for non-OA trials.
    """
    if trial.get("open_access") == "1":
        return "oa"
    if not config.oa_only and _pdf_path(trial, config).exists():
        return "pdf"
    return "none"


def _has_full_text(trial: dict[str, str], config: Config) -> bool:
    """Full text comes from an open-access XML fetch or a local article PDF."""
    return _text_source(trial, config) != "none"


def _in_split(config: Config, trial: dict[str, str]) -> bool:
    return bool(trial.get("nct_id")) and (
        config.split == "all" or trial.get("split") == config.split
    )


def _select_trials(config: Config, trials: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        trial
        for trial in trials
        if _in_split(config, trial)
        and (not config.oa_only or trial.get("open_access") == "1")
        and (not config.full_text or _has_full_text(trial, config))
    ]


def _holdout_lock_path(bench_dir: Path) -> Path:
    return bench_dir / "results" / HOLDOUT_LOCK_NAME


def _legacy_holdout_results(results_dir: Path) -> list[Path]:
    return sorted(results_dir.glob("holdout*.json")) if results_dir.exists() else []


def _legacy_for_mode(paths: list[Path], mode: str) -> list[Path]:
    if mode == "baseline":
        return [path for path in paths if "baseline" in path.name]
    return [path for path in paths if "baseline" not in path.name]


def _includes_holdout(selected: list[dict[str, str]]) -> bool:
    return any(trial.get("split") == "holdout" for trial in selected)


def _lock_mode(config: Config) -> str:
    return "baseline" if config.baseline else "trialguard"


def gold_content_hash(bench_dir: Path) -> str:
    """SHA-256 over both gold CSVs so a label edit after freezing is detectable."""
    digest = hashlib.sha256()
    for name in ("gold_trials.csv", "gold_outcomes.csv"):
        path = bench_dir / name
        text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _read_lock(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Read the per-mode, append-only ledger; tolerate the previous single-object format."""
    if not path.exists():
        return {slot: [] for slot in LOCK_SLOTS}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HoldoutLocked(f"{path} is unreadable ({exc}); refusing to run the holdout") from exc
    if not isinstance(data, dict):
        raise HoldoutLocked(f"{path} is malformed; refusing to run the holdout")
    if any(slot in data for slot in LOCK_SLOTS):
        return {slot: list(data.get(slot) or []) for slot in LOCK_SLOTS}
    # Legacy single-payload lock: any such file is a prior trialguard holdout run.
    return {"trialguard": [data], "baseline": []}


def ensure_holdout_allowed(config: Config, selected: list[dict[str, str]]) -> None:
    """Refuse a second holdout run of the same mode unless explicitly forced.

    TrialGuard and the LLM-only baseline each get exactly one holdout evaluation in
    their own slot of the append-only ledger, so running one never blocks the other.
    """
    if not _includes_holdout(selected) or config.force_holdout:
        return
    lock = _holdout_lock_path(config.bench_dir)
    mode = _lock_mode(config)
    entries = _read_lock(lock)[mode] if lock.exists() else []
    legacy = _legacy_for_mode(
        _legacy_holdout_results(config.bench_dir / "results"), mode
    )
    if entries or legacy:
        names = ([lock.name] if entries else []) + [path.name for path in legacy]
        raise HoldoutLocked(
            f"holdout already run for {mode} "
            f"({', '.join(names)}); the holdout runs exactly once per mode. "
            "Pass --i-know-holdout-is-final to rerun deliberately"
        )


def write_holdout_lock(
    config: Config,
    selected: list[dict[str, str]],
    split_hash: str | None,
    gold_sha256: str,
) -> dict[str, Any]:
    """Append this run to its mode's slot in the fixed-path, append-only lock."""
    entry: dict[str, Any] = {
        "mode": _lock_mode(config),
        "git_sha": git_sha(),
        "split_hash": split_hash,
        "gold_sha256": gold_sha256,
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "argv": list(config.argv),
        "force_holdout": config.force_holdout,
        "n_holdout_trials": sum(1 for trial in selected if trial.get("split") == "holdout"),
    }
    path = _holdout_lock_path(config.bench_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _read_lock(path) if path.exists() else {slot: [] for slot in LOCK_SLOTS}
    data.setdefault(entry["mode"], []).append(entry)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)
    return entry


def default_out(config: Config) -> Path:
    name = config.split
    if config.oa_only:
        name += "-oa"
    if config.full_text:
        name += "-fulltext"
    if config.baseline:
        name += "-baseline"
    return config.bench_dir / "results" / f"{name}.json"


def split_hash(bench_dir: Path) -> str | None:
    path = bench_dir / "split.sha256"
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8").strip() or None


def verify_split_hash(config: Config, trials: list[dict[str, str]]) -> str | None:
    """The committed fingerprint must match the CSV before any run may proceed."""
    recorded = split_hash(config.bench_dir)
    needs_holdout = config.split in ("holdout", "all") or any(
        trial.get("split") == "holdout" for trial in trials
    )
    if recorded is None:
        if needs_holdout:
            raise HoldoutLocked(
                f"{config.bench_dir / 'split.sha256'} is missing; "
                "run bench/split.py and commit its fingerprint before touching the holdout"
            )
        return None
    actual = recompute_split_hash(trials)
    if recorded != actual:
        raise HoldoutLocked(
            f"split fingerprint mismatch: {config.bench_dir / 'split.sha256'} records "
            f"{recorded[:12]}… but gold_trials.csv hashes to {actual[:12]}…; "
            "the split was edited after it was frozen"
        )
    return recorded


def git_sha() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None


def _registered_predictions(decisions: Any) -> dict[str, str]:
    """One category per registered id; prefer a non-MATCHED category over a matched one."""
    best: dict[str, tuple[tuple[int, int], str]] = {}
    for order, decision in enumerate(decisions):
        registered_id = decision.registered_id
        if registered_id is None:
            continue
        category = SCORED_AS.get(_label(decision.category), _label(decision.category))
        rank = (0 if category != "MATCHED_EXACT" else 1, order)
        if registered_id not in best or rank < best[registered_id][0]:
            best[registered_id] = (rank, category)
    return {registered_id: category for registered_id, (_, category) in best.items()}


def _absorbed_indices(decisions: Any) -> set[int]:
    absorbed: set[int] = set()
    for decision in decisions:
        absorbed.update(getattr(decision, "absorbed", ()) or ())
    return absorbed


def _predicted_counts(decisions: Any, registered: dict[str, str]) -> dict[str, int]:
    """One count per decision: every NEW_* decision counts, even with reported_index=None.

    Reported indices that ``Decision.absorbed`` explains as extra timepoints of a matched
    registered outcome are not new outcomes.
    """
    counts = metrics.category_counts(registered.values())
    absorbed = _absorbed_indices(decisions)
    for decision in decisions:
        category = _label(decision.category)
        if category not in NEW_CATEGORIES or decision.registered_id is not None:
            continue
        if decision.reported_index is not None and decision.reported_index in absorbed:
            continue
        counts[category] += 1
    return counts


def _gold_counts(trial: dict[str, str], outcomes: list[dict[str, str]]) -> dict[str, int]:
    counts = metrics.category_counts(row["gold_category"] for row in outcomes)
    counts["NEW_PRIMARY"] = int(trial["gold_new_primary"])
    counts["NEW_SECONDARY"] = int(trial["gold_new_secondary"])
    return counts


def _validate_trial_gold(trial: dict[str, str], outcomes: list[dict[str, str]]) -> None:
    nct_id = trial.get("nct_id") or "?"
    if not outcomes:
        raise GoldValidationError(
            f"row {trial['_line']} ({nct_id}): no registered outcomes in gold_outcomes.csv"
        )
    for row in outcomes:
        category = row.get("gold_category", "")
        registered_id = row.get("registered_id")
        if category not in metrics.REGISTERED_CATEGORIES:
            raise GoldValidationError(
                f"row {row['_line']} ({nct_id} {registered_id}): "
                f"gold_category {category!r} is not one of "
                f"{list(metrics.REGISTERED_CATEGORIES)}"
            )
        role = (row.get("role") or "").strip()
        if role not in ("primary", "secondary"):
            raise GoldValidationError(
                f"row {row['_line']} ({nct_id} {registered_id}): role {role!r} "
                "must be 'primary' or 'secondary'"
            )
        if role == "primary" and category in SECONDARY_ONLY_CATEGORIES:
            raise GoldValidationError(
                f"row {row['_line']} ({nct_id} {registered_id}): {category} is only "
                "valid on a secondary row"
            )
        if role == "secondary" and category in PRIMARY_ONLY_CATEGORIES:
            raise GoldValidationError(
                f"row {row['_line']} ({nct_id} {registered_id}): {category} is only "
                "valid on a primary row"
            )

    new_counts: dict[str, int] = {}
    for column in ("gold_new_primary", "gold_new_secondary"):
        raw = trial.get(column, "")
        try:
            value = int(raw)
        except (TypeError, ValueError):
            raise GoldValidationError(
                f"row {trial['_line']} ({nct_id}): {column} {raw!r} is not an integer"
            ) from None
        if value < 0:
            raise GoldValidationError(
                f"row {trial['_line']} ({nct_id}): {column} {value} is negative"
            )
        new_counts[column] = value
    if trial.get("gold_discrepant") not in ("0", "1"):
        raise GoldValidationError(
            f"row {trial['_line']} ({nct_id}): gold_discrepant "
            f"{trial.get('gold_discrepant')!r} must be 0 or 1"
        )

    major = new_counts["gold_new_primary"] > 0
    for row in outcomes:
        category = row.get("gold_category", "")
        if category in ("PRIMARY_DEMOTED", "SECONDARY_PROMOTED", "MISSING_PRIMARY"):
            major = True
        if category == "METRIC_CHANGED" and (row.get("role") or "").strip() == "primary":
            major = True
    expected = "1" if major else "0"
    if trial["gold_discrepant"] != expected:
        raise GoldValidationError(
            f"row {trial['_line']} ({nct_id}): gold_discrepant is "
            f"{trial['gold_discrepant']} but the major-set rule gives {expected} "
            "(PRIMARY_DEMOTED, SECONDARY_PROMOTED, MISSING_PRIMARY, NEW_PRIMARY, "
            "or primary METRIC_CHANGED)"
        )


def _reject_duplicate_trials(trials: list[dict[str, str]]) -> None:
    seen: dict[str, str] = {}
    for row in trials:
        nct_id = (row.get("nct_id") or "").strip()
        if not nct_id:
            continue
        if nct_id in seen:
            raise GoldValidationError(
                f"row {row['_line']} ({nct_id}): duplicate nct_id, already on row "
                f"{seen[nct_id]} of gold_trials.csv"
            )
        seen[nct_id] = row["_line"]


def _reject_duplicate_outcomes(outcomes: list[dict[str, str]]) -> None:
    seen: dict[tuple[str, str], str] = {}
    for row in outcomes:
        nct_id = (row.get("nct_id") or "").strip()
        registered_id = (row.get("registered_id") or "").strip()
        if not registered_id:
            raise GoldValidationError(
                f"row {row['_line']} ({nct_id}): registered_id is blank in gold_outcomes.csv"
            )
        key = (nct_id, registered_id)
        if key in seen:
            raise GoldValidationError(
                f"row {row['_line']} ({nct_id} {registered_id}): duplicate "
                f"(nct_id, registered_id), already on row {seen[key]} of gold_outcomes.csv"
            )
        seen[key] = row["_line"]


def validate_config(
    config: Config,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], str | None]:
    """Preflight shared by main() and run(): refuse before spending or writing anything."""
    if config.runs < 1:
        raise ValueError("runs must be >= 1")
    if config.oa_only and config.full_text:
        raise ValueError("--oa-only and --full-text are mutually exclusive")
    if config.max_usd is not None and config.max_usd <= 0:
        raise ValueError("--max-usd must be > 0")
    trials = _read_csv(config.bench_dir / "gold_trials.csv", TRIALS_COLUMNS)
    outcomes_rows = _read_csv(config.bench_dir / "gold_outcomes.csv", OUTCOMES_COLUMNS)
    _reject_duplicate_trials(trials)
    _reject_duplicate_outcomes(outcomes_rows)

    selected = _select_trials(config, trials)
    if not selected:
        raise EmptyBenchmarkError(
            f"no trials selected for split {config.split!r}"
            + (" (and --oa-only)" if config.oa_only else "")
            + (" (and --full-text)" if config.full_text else "")
            + f" in {config.bench_dir / 'gold_trials.csv'}"
        )
    # The fingerprint is checked before planning too: a --plan-only preview must not
    # describe a split that has been edited since it was frozen.
    recorded_hash = verify_split_hash(config, trials)

    outcomes_by_trial: dict[str, list[dict[str, str]]] = {}
    for row in outcomes_rows:
        outcomes_by_trial.setdefault(row["nct_id"], []).append(row)
    for trial in selected:
        _validate_trial_gold(trial, outcomes_by_trial.get(trial["nct_id"], []))
    return trials, outcomes_rows, selected, recorded_hash


def plan_line(config: Config, trials: list[dict[str, str]]) -> str:
    """One line printed before any network call: what will run and what it may cost."""
    selected = _select_trials(config, trials)
    sources = Counter(_text_source(trial, config) for trial in selected)
    excluded = [
        trial["nct_id"]
        for trial in trials
        if _in_split(config, trial) and not _has_full_text(trial, config)
    ]
    parts = [
        f"split={config.split}",
        f"trials={len(selected)}",
        f"runs={config.runs}",
        f"audits={len(selected) * config.runs}",
        f"oa={sources['oa']}",
        f"pdf={sources['pdf']}",
    ]
    if config.full_text:
        parts.append(f"excluded_no_full_text={len(excluded)}")
    else:
        parts.append(f"no_text={sources['none']}")
    if config.max_usd is not None:
        parts.append(f"max_usd=${config.max_usd:.2f}")
    parts.append("baseline" if config.baseline else "trialguard")
    return "PLAN: " + " ".join(parts)


def _pdf_for(trial: dict[str, str], config: Config) -> tuple[bytes | None, str | None]:
    source = _text_source(trial, config)
    path = _pdf_path(trial, config)
    if source == "pdf":
        return path.read_bytes(), None
    if source == "oa":
        return None, None
    return None, f"no open-access text and no PDF at {path}"


def _drift_flags(result: Any) -> list[str]:
    registry = getattr(result, "registry", None)
    return [_label(flag) for flag in (getattr(registry, "drift_flags", ()) or ())]


def _usage_json(usage: Any) -> dict[str, float | int]:
    return {
        "usd": float(getattr(usage, "usd", 0.0)),
        "input_tokens": int(getattr(usage, "input_tokens", 0)),
        "output_tokens": int(getattr(usage, "output_tokens", 0)),
    }


def _record_usage(usages: list[Any], holder: Any) -> None:
    usage = getattr(holder, "usage", None)
    if usage is not None:
        usages.append(usage)


def _outcome_keys(nct_id: str, decisions: Any) -> dict[str, str]:
    """Stability keys: one per registered outcome, plus one per novel outcome.

    A registered decision contributes only its ``:reg:{registered_id}`` key, so a
    verdict swap flips exactly one key per outcome. ``:cat:{category}#{ordinal}`` keys
    exist only for genuinely new (``NEW_*``, no registered id, not absorbed) outcomes.
    """
    keys = {
        f"{nct_id}:reg:{registered_id}": category
        for registered_id, category in _registered_predictions(decisions).items()
    }
    absorbed = _absorbed_indices(decisions)
    per_category: dict[str, int] = {}
    for decision in decisions:
        category = _label(decision.category)
        if category not in NEW_CATEGORIES or decision.registered_id is not None:
            continue
        if decision.reported_index is not None and decision.reported_index in absorbed:
            continue
        ordinal = per_category.get(category, 0)
        per_category[category] = ordinal + 1
        keys[f"{nct_id}:cat:{category}#{ordinal}"] = category
    return keys


def _metrics_block(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not records:
        return None
    gold_map: dict[str, str] = {}
    pred_map: dict[str, str] = {}
    gold_counts: dict[str, dict[str, int]] = {}
    pred_counts: dict[str, dict[str, int]] = {}
    gold_discrepant: dict[str, bool] = {}
    pred_discrepant: dict[str, bool] = {}
    for record in records:
        nct_id = record["nct_id"]
        coarse = bool(record.get("coarse"))
        for outcome in record["registered"]:
            key = f"{nct_id}:{outcome['registered_id']}"
            gold_map[key] = outcome["gold"]
            if outcome["pred"] is not None:
                pred = outcome["pred"]
                pred_map[key] = _coarse_category(pred) if coarse else pred
        gold_counts[nct_id] = record["gold_counts"]
        pred_counts[nct_id] = record["pred_counts"]
        gold_discrepant[nct_id] = record["gold_discrepant"]
        pred_discrepant[nct_id] = record["pred_discrepant"]

    outcome_report = metrics.outcome_metrics(gold_map, pred_map)
    tn, fp, fn, tp = metrics.confusion(gold_discrepant, pred_discrepant)
    coarse_only = all(record.get("coarse") for record in records)
    if coarse_only:
        # COMPare does not record whether a novel outcome was primary or secondary,
        # so all novel counts live in gold_new_secondary. Compare that with the
        # predicted NEW_PRIMARY + NEW_SECONDARY count.
        novel_gold = {
            record["nct_id"]: {"NEW_SECONDARY": record["gold_new_secondary"]}
            for record in records
        }
        novel_pred = {
            record["nct_id"]: {"NEW_SECONDARY": record["pred_new_total"]}
            for record in records
        }
        count_mae = metrics.count_mae(
            novel_gold, novel_pred, categories=("NEW_SECONDARY",)
        )
    else:
        count_mae = metrics.count_mae(gold_counts, pred_counts)
    return {
        "n_trials": len(records),
        "coarse_only": coarse_only,
        "outcome": {
            "n": outcome_report.n,
            "macro_f1": outcome_report.macro_f1,
            "per_category": {
                category: _category_json(score)
                for category, score in outcome_report.per_category.items()
            },
        },
        "missing_outcomes": {
            category: _category_json(outcome_report.per_category[category])
            if category in outcome_report.per_category
            else {"precision": None, "recall": None, "f1": None, "support": 0, "predicted": 0}
            for category in ("MISSING_PRIMARY", "MISSING_SECONDARY")
        },
        "count_mae": count_mae,
        "trial": {
            "n": len(records),
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "balanced_accuracy": metrics.balanced_accuracy(gold_discrepant, pred_discrepant),
            "mcc": metrics.mcc(gold_discrepant, pred_discrepant),
        },
    }


def _category_json(score: metrics.CategoryScore) -> dict[str, Any]:
    return {
        "precision": score.precision,
        "recall": score.recall,
        "f1": score.f1,
        "support": score.support,
        "predicted": score.predicted,
    }


def run(
    config: Config,
    *,
    audit_fn: Callable[..., Any],
    client: Any,
    llm: Any,
    embedder: Any,
    argv: list[str] | None = None,
) -> dict[str, Any]:
    if argv is not None:
        config.argv = tuple(argv)
    trials, outcomes_rows, selected, recorded_hash = validate_config(config)
    if config.plan_only:
        # plan_only is a CLI preview. run() would audit, so refuse it here instead of
        # letting a direct call with plan_only=True slip past the holdout hash check
        # above and actually run the holdout.
        raise ValueError("plan_only is a CLI-only mode; run() would audit the split")
    ensure_holdout_allowed(config, selected)
    gold_hash = gold_content_hash(config.bench_dir)
    guard_holdout = _includes_holdout(selected)
    holdout_lock: dict[str, Any] | None = None

    outcomes_by_trial: dict[str, list[dict[str, str]]] = {}
    for row in outcomes_rows:
        outcomes_by_trial.setdefault(row["nct_id"], []).append(row)

    usages: list[Any] = []
    aligned_flags: list[bool] = []
    per_trial: list[dict[str, Any]] = []
    drift_flagged: list[dict[str, Any]] = []
    abstract_only: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    run_outcome_maps: list[dict[str, str]] = [{} for _ in range(config.runs)]
    run_trial_maps: list[dict[str, str]] = [{} for _ in range(config.runs)]
    n_attempted = 0
    budget_stop: dict[str, Any] | None = None

    for trial in selected:
        nct_id = trial["nct_id"]
        spent_usd = sum(float(getattr(usage, "usd", 0.0)) for usage in usages)
        if config.max_usd is not None and spent_usd >= config.max_usd:
            budget_stop = {"stopped_at_nct": nct_id}
            break
        n_attempted += 1
        outcomes = outcomes_by_trial.get(nct_id, [])
        # Audit the paper COMPare actually assessed (DOI/PMID when known), not
        # whatever RESULT reference the resolver finds for the NCT id today.
        # A publication shared by two registrations (COMPare 19A/19B) pins the
        # audit to the trial's own NCT id; the resolver still returns the pinned
        # paper because both registrations cite it.
        audit_nct = (trial.get("audit_nct") or "").strip()
        identifier = (
            audit_nct or trial.get("doi") or trial.get("pmid") or nct_id
        ).strip()
        pdf, pdf_problem = _pdf_for(trial, config)
        if pdf_problem:
            skipped.append({"nct_id": nct_id, "reason": pdf_problem})
            continue

        results: list[Any] = []
        failure: str | None = None
        for attempt in range(config.runs):
            if guard_holdout and holdout_lock is None:
                # Written immediately before the first paid call: a run that skips
                # everything never burns the lock, a mid-run crash still leaves it.
                holdout_lock = write_holdout_lock(
                    config, selected, recorded_hash, gold_hash
                )
            try:
                result = audit_fn(
                    identifier, client=client, llm=llm, embedder=embedder, pdf=pdf
                )
            except Exception as exc:
                _record_usage(usages, exc)
                failure = f"audit failed on run {attempt + 1}: {exc}"
                break
            _record_usage(usages, result)
            resolved_nct = getattr(getattr(result, "ids", None), "nct_id", None)
            if resolved_nct != nct_id:
                # A different paper is a measurement error, never a scored outcome.
                failure = (
                    f"paper resolved to {resolved_nct or 'nothing'} from "
                    f"{identifier!r}, expected {nct_id}"
                )
                break
            results.append(result)
        if failure is not None:
            # Any failed repeat makes the trial incomplete: it is skipped, never in
            # per_trial/stability/metrics, but its spend still counts in the total.
            skipped.append({"nct_id": nct_id, "reason": failure})
            continue
        if not results:
            continue

        first = results[0]
        flags = _drift_flags(first)
        registered = _registered_predictions(first.decisions)
        coarse = trial.get("source") == COARSE_SOURCE
        pred_counts = _predicted_counts(first.decisions, registered)
        # COMPare's trial-level verdict is "was any primary outcome missing?", but
        # gold_discrepant only sees outcomes that have a gold row. Keep the
        # prediction symmetric: a MISSING_PRIMARY on an unlabelled registered
        # outcome must not manufacture a false positive.
        gold_ids = {row["registered_id"] for row in outcomes}

        def trial_discrepant(result: Any, predictions: dict[str, str]) -> bool:
            if coarse:
                return any(
                    predictions.get(registered_id) == "MISSING_PRIMARY"
                    for registered_id in gold_ids
                )
            return bool(result.discrepant)

        pred_discrepant = trial_discrepant(first, registered)

        if _label(first.paper_source) == "abstract_only":
            abstract_only.append(
                {
                    "nct_id": nct_id,
                    "journal": trial.get("journal", ""),
                    "gold_discrepant": trial["gold_discrepant"] == "1",
                    "pred_discrepant": pred_discrepant,
                    "registered": [
                        {"registered_id": row["registered_id"], "gold": row["gold_category"],
                         "pred": registered.get(row["registered_id"])}
                        for row in outcomes
                    ],
                    "gold_counts": _gold_counts(trial, outcomes),
                    "pred_counts": pred_counts,
                    "note": "abstract_only suppresses MISSING_*; excluded from headline",
                }
            )
            continue

        for index, result in enumerate(results):
            run_outcome_maps[index].update(_outcome_keys(nct_id, result.decisions))
            # Compare trials use the coarse prediction for stability too, so a
            # MISSING_PRIMARY on an unlabelled registered outcome (or a differing
            # fine verdict) does not register as an unstable trial.
            run_pred = trial_discrepant(result, _registered_predictions(result.decisions))
            run_trial_maps[index][nct_id] = (
                "DISCREPANT" if run_pred else "CONSISTENT"
            )

        aligned_flags.extend(bool(getattr(item, "aligned", False)) for item in first.reported)
        record: dict[str, Any] = {
            "nct_id": nct_id,
            "journal": trial.get("journal", ""),
            "paper_source": _label(first.paper_source),
            "coarse": coarse,
            "gold_discrepant": trial["gold_discrepant"] == "1",
            "pred_discrepant": pred_discrepant,
            "gold_new_secondary": int(trial["gold_new_secondary"]),
            "pred_new_total": pred_counts["NEW_PRIMARY"] + pred_counts["NEW_SECONDARY"],
            "drift_flags": flags,
            "registered": [
                {
                    "registered_id": row["registered_id"],
                    "gold": row["gold_category"],
                    "pred": registered.get(row["registered_id"]),
                }
                for row in outcomes
            ],
            "gold_counts": _gold_counts(trial, outcomes),
            "pred_counts": pred_counts,
            "usage": _usage_json(first.usage),
        }
        per_trial.append(record)
        if DRIFT_AFTER_PUBLICATION in flags:
            drift_flagged.append(record)

    if not per_trial:
        raise EmptyBenchmarkError(
            "no trial produced a usable result; refusing to write metrics or a result file"
        )

    headline = _metrics_block(per_trial)
    assert headline is not None
    no_drift_records = [
        record for record in per_trial if DRIFT_AFTER_PUBLICATION not in record["drift_flags"]
    ]
    no_drift = _metrics_block(no_drift_records)

    outcome_stability: float | None = None
    trial_stability: float | None = None
    if config.runs > 1:
        if any(run_outcome_maps):
            outcome_stability = metrics.stability(run_outcome_maps)
        if any(run_trial_maps):
            trial_stability = metrics.trial_stability(run_trial_maps)

    total_usd = sum(float(getattr(usage, "usd", 0.0)) for usage in usages)
    billed_runs = len(usages)
    n_trials = len(per_trial)
    trials_not_run = [trial["nct_id"] for trial in selected[n_attempted:]]
    source_counts = Counter(record["paper_source"] for record in per_trial)
    no_full_text = [
        trial["nct_id"]
        for trial in trials
        if _in_split(config, trial) and not _has_full_text(trial, config)
    ]
    result: dict[str, Any] = {
        "config": {
            "split": config.split,
            "oa_only": config.oa_only,
            "full_text": config.full_text,
            "runs": config.runs,
            "baseline": config.baseline,
            "max_usd": config.max_usd,
            "force_holdout": config.force_holdout,
            "argv": list(config.argv),
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(),
        "split_hash": recorded_hash,
        "gold_sha256": gold_hash,
        "holdout_lock": holdout_lock,
        "n_trials": n_trials,
        "n_outcome_decisions": headline["outcome"]["n"],
        "n_drift_flagged": len(drift_flagged),
        "n_abstract_only": len(abstract_only),
        "stability": {
            "runs": config.runs,
            "outcome_decisions": outcome_stability,
            "trials": trial_stability,
        },
        "paper_sources": {
            "scored": dict(source_counts),
            "n_scored": n_trials,
            "n_abstract_only": len(abstract_only),
            "n_skipped": len(skipped),
            "n_no_full_text": len(no_full_text),
            "no_full_text": no_full_text,
        },
        "budget": {
            "max_usd": config.max_usd,
            "stopped": budget_stop is not None,
            "spent_usd": total_usd,
            "n_trials_selected": len(selected),
            "n_trials_run": n_attempted,
            "n_trials_not_run": len(trials_not_run),
            "trials_not_run": trials_not_run,
            **({"stopped_at_nct": budget_stop["stopped_at_nct"]} if budget_stop else {}),
        },
        "metrics": {
            **headline,
            "stability": outcome_stability,
            "trial_stability": trial_stability,
            "alignment_rate": metrics.alignment_rate(aligned_flags),
            "n_quotes": len(aligned_flags),
            "cost": metrics.cost_metrics(usages),
            "total_usd": total_usd,
            "mean_usd_per_paper_per_run": (total_usd / billed_runs) if billed_runs else 0.0,
        },
        "metrics_no_drift": no_drift,
        "per_trial": per_trial,
        "excluded_drift": [
            {
                "nct_id": record["nct_id"],
                "drift_flags": record["drift_flags"],
                "paper_source": record["paper_source"],
                "gold_discrepant": record["gold_discrepant"],
                "pred_discrepant": record["pred_discrepant"],
                "gold_counts": record["gold_counts"],
                "pred_counts": record["pred_counts"],
                "registered": record["registered"],
            }
            for record in drift_flagged
        ],
        "abstract_only_excluded": abstract_only,
        "usage": {
            "total_usd": total_usd,
            "total_input_tokens": sum(int(getattr(usage, "input_tokens", 0)) for usage in usages),
            "total_output_tokens": sum(int(getattr(usage, "output_tokens", 0)) for usage in usages),
        },
        "skipped": skipped,
    }

    out_path = config.out or default_out(config)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp = out_path.with_name(out_path.name + ".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, out_path)
    return result


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _fmt_class(value: float | None, digits: int = 3) -> str:
    return "n/a (single-class gold)" if value is None else f"{value:.{digits}f}"


def _print_metrics(block: dict[str, Any]) -> None:
    trial = block["trial"]
    count_label = "Novel-count MAE" if block.get("coarse_only") else "Count MAE"
    print(f"| N trials | {block['n_trials']} |")
    print(f"| Outcome decisions | {block['outcome']['n']} |")
    print(f"| Outcome macro-F1 | {_fmt(block['outcome']['macro_f1'])} |")
    print(f"| {count_label} | {_fmt(block['count_mae'])} |")
    print(f"| Balanced accuracy | {_fmt_class(trial['balanced_accuracy'])} |")
    print(f"| MCC | {_fmt_class(trial['mcc'])} |")


def print_markdown(result: dict[str, Any]) -> None:
    metrics_json = result["metrics"]
    stability = result["stability"]
    print("| Metric | Value |")
    print("| --- | --- |")
    _print_metrics(metrics_json)
    print(
        f"| Outcome-decision stability ({stability['runs']} runs) "
        f"| {_fmt(stability['outcome_decisions'])} |"
    )
    print(f"| Trial stability ({stability['runs']} runs) | {_fmt(stability['trials'])} |")
    print(
        f"| Quote alignment rate (N = {metrics_json['n_quotes']} quotes) "
        f"| {_fmt(metrics_json['alignment_rate'])} |"
    )
    print(f"| Total USD (all runs) | {_fmt(metrics_json['total_usd'], 5)} |")
    print(
        "| Mean USD / paper / run "
        f"| {_fmt(metrics_json['mean_usd_per_paper_per_run'], 5)} |"
    )
    print(f"| Mean tokens / paper | {_fmt(metrics_json['cost']['mean_tokens'], 1)} |")
    print(f"| Drift-flagged trials (still in headline) | {result['n_drift_flagged']} |")
    print(f"| abstract_only trials excluded | {result['n_abstract_only']} |")
    sources = result["paper_sources"]
    scored = ", ".join(
        f"{source}={count}" for source, count in sorted(sources["scored"].items())
    )
    print(f"| Paper sources (scored trials) | {scored or 'none'} |")
    print(f"| Trials with no full text (open access or PDF) | {sources['n_no_full_text']} |")
    budget = result["budget"]
    if budget["max_usd"] is not None:
        state = "cap reached" if budget["stopped"] else "within cap"
        print(
            f"| Budget cap ${budget['max_usd']:.2f} | {state}; "
            f"{budget['n_trials_run']}/{budget['n_trials_selected']} trials run, "
            f"${budget['spent_usd']:.5f} spent |"
        )

    n_trials = result["n_trials"]
    if n_trials < MIN_CI_N:
        print("\n> No confidence intervals (N too small).")
    if result["config"]["split"] in ("holdout", "all") and n_trials < MIN_HOLDOUT_N:
        print(f"\n> Holdout N = {n_trials} (< {MIN_HOLDOUT_N}): lead with outcome-level numbers.")

    per_category = metrics_json["outcome"]["per_category"]
    if per_category:
        print(
            f"\n| Category (N = {n_trials} trials, "
            f"{metrics_json['outcome']['n']} outcome decisions) "
            "| Precision | Recall | F1 | Support | Predicted |"
        )
        print("| --- | --- | --- | --- | --- | --- |")
        for category, score in sorted(per_category.items()):
            print(
                f"| {category} | {_fmt(score['precision'])} | {_fmt(score['recall'])} "
                f"| {_fmt(score['f1'])} | {score['support']} | {score['predicted']} |"
            )

    print(
        f"\n### Missing-outcome detection (N = {n_trials} trials, "
        f"{metrics_json['outcome']['n']} outcome decisions)"
    )
    print("| Category | Precision | Recall | F1 | Support | Predicted |")
    print("| --- | --- | --- | --- | --- | --- |")
    for category, score in metrics_json["missing_outcomes"].items():
        print(
            f"| {category} | {_fmt(score['precision'])} | {_fmt(score['recall'])} "
            f"| {_fmt(score['f1'])} | {score['support']} | {score['predicted']} |"
        )

    budget = result["budget"]
    if budget["stopped"]:
        print(
            f"\n> Stopped launching new audits at --max-usd ${budget['max_usd']:.2f} "
            f"before {budget['stopped_at_nct']} after ${budget['spent_usd']:.5f} over "
            f"{budget['n_trials_run']} of {budget['n_trials_selected']} trials."
        )
        not_run = budget.get("trials_not_run") or []
        if not_run:
            print(f"> Trials not run: {', '.join(not_run)}")

    no_drift = result.get("metrics_no_drift")
    if no_drift:
        print(f"\n### Without registry drift (N = {no_drift['n_trials']} trials)")
        print("| Metric | Value |")
        print("| --- | --- |")
        _print_metrics(no_drift)

    if result["excluded_drift"]:
        print(
            "\n### Registry changed after publication "
            f"(N = {result['n_drift_flagged']}, reported separately, still in headline)"
        )
        print("| NCT | Flags | Gold discrepant | Predicted discrepant | Gold counts | Predicted counts |")
        print("| --- | --- | --- | --- | --- | --- |")
        for row in result["excluded_drift"]:
            gold_counts = ", ".join(
                f"{key}={value}" for key, value in row["gold_counts"].items() if value
            )
            pred_counts = ", ".join(
                f"{key}={value}" for key, value in row["pred_counts"].items() if value
            )
            print(
                f"| {row['nct_id']} | {', '.join(row['drift_flags'])} "
                f"| {row['gold_discrepant']} | {row['pred_discrepant']} "
                f"| {gold_counts or '-'} | {pred_counts or '-'} |"
            )

    if result["abstract_only_excluded"]:
        print(
            "\n### abstract_only (excluded from headline; MISSING_* suppressed) "
            f"(N = {result['n_abstract_only']})"
        )
        print("| NCT | Gold discrepant | Predicted discrepant |")
        print("| --- | --- | --- |")
        for row in result["abstract_only_excluded"]:
            print(
                f"| {row['nct_id']} | {row['gold_discrepant']} | {row['pred_discrepant']} |"
            )

    if result["skipped"]:
        print("\n### Skipped")
        for row in result["skipped"]:
            print(f"- {row['nct_id']}: {row['reason']}")


COMPARE_ROWS = (
    ("Trials selected", "budget.n_trials_selected"),
    ("Trials scored", "n_trials"),
    ("Budget stopped", "budget.stopped"),
    ("Trials not run", "budget.n_trials_not_run"),
    ("Outcome decisions", "n_outcome_decisions"),
    ("Outcome macro-F1", "metrics.outcome.macro_f1"),
    ("MISSING_PRIMARY precision", "metrics.missing_outcomes.MISSING_PRIMARY.precision"),
    ("MISSING_PRIMARY recall", "metrics.missing_outcomes.MISSING_PRIMARY.recall"),
    ("MISSING_PRIMARY F1", "metrics.missing_outcomes.MISSING_PRIMARY.f1"),
    ("MISSING_SECONDARY precision", "metrics.missing_outcomes.MISSING_SECONDARY.precision"),
    ("MISSING_SECONDARY recall", "metrics.missing_outcomes.MISSING_SECONDARY.recall"),
    ("MISSING_SECONDARY F1", "metrics.missing_outcomes.MISSING_SECONDARY.f1"),
    ("Count MAE", "metrics.count_mae"),
    ("Balanced accuracy", "metrics.trial.balanced_accuracy"),
    ("MCC", "metrics.trial.mcc"),
    ("Outcome-decision stability", "stability.outcome_decisions"),
    ("Trial stability", "stability.trials"),
    ("Mean USD / paper / run", "metrics.mean_usd_per_paper_per_run"),
    ("Mean tokens / paper", "metrics.cost.mean_tokens"),
    ("Total USD", "usage.total_usd"),
)


def _compare_cell(result: dict[str, Any], key: str) -> str:
    node: Any = result
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return "n/a"
        node = node[part]
    if node is None:
        return "n/a"
    if isinstance(node, float):
        if "usd" in key:
            return f"{node:.5f}"
        if "tokens" in key:
            return f"{node:.1f}"
        return f"{node:.3f}"
    return str(node)


def compare_results(paths: list[Path]) -> int:
    """Print two result files side by side without re-running anything."""
    results = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    print("| Metric | " + " | ".join(path.stem for path in paths) + " |")
    print("| --- |" + " --- |" * len(paths))
    for label, key in COMPARE_ROWS:
        cells = " | ".join(_compare_cell(result, key) for result in results)
        print(f"| {label} | {cells} |")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "holdout", "all"), default="dev")
    parser.add_argument("--oa-only", action="store_true", help="only open-access trials (no PDFs)")
    parser.add_argument(
        "--full-text",
        action="store_true",
        help="keep trials with open-access text or a local data/papers/<NCT>.pdf",
    )
    parser.add_argument("--runs", type=int, default=1, help="repeat each audit K times for stability")
    parser.add_argument("--baseline", action="store_true", help="use the LLM-only baseline")
    parser.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help="stop launching new audits once cumulative spend reaches this many USD",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="print the plan line for the selected trials and exit without auditing",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--compare",
        type=Path,
        nargs=2,
        metavar=("A.json", "B.json"),
        help="print two result files side by side and exit",
    )
    parser.add_argument(
        "--i-know-holdout-is-final",
        action="store_true",
        help="allow rerunning the holdout split (the holdout runs exactly once)",
    )
    parser.add_argument("--bench-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--papers-dir", type=Path, default=PAPERS_DIR)
    return parser


def _load_dotenv(path: Path, environ: dict[str, str] | None = None) -> None:
    """Load a .env from the repo root with a tiny parser (no new dependency)."""
    target = os.environ if environ is None else environ
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in target:
            target[key] = value


def main(
    argv: list[str] | None = None,
    *,
    audit_fn: Callable[..., Any] | None = None,
    client: Any = None,
    llm: Any = None,
    embedder: Any = None,
) -> int:
    args = build_parser().parse_args(argv)
    if args.compare:
        return compare_results(args.compare)
    config = Config(
        split=args.split,
        oa_only=args.oa_only,
        full_text=args.full_text,
        runs=args.runs,
        baseline=args.baseline,
        max_usd=args.max_usd,
        plan_only=args.plan_only,
        out=args.out,
        force_holdout=args.i_know_holdout_is_final,
        bench_dir=args.bench_dir,
        papers_dir=args.papers_dir,
        argv=tuple(sys.argv[1:] if argv is None else argv),
    )

    try:
        _load_dotenv(ROOT / ".env")
        if config.runs < 1:
            raise ValueError("--runs must be >= 1")
        trials, _, selected, _ = validate_config(config)
        print(plan_line(config, trials))
        if config.plan_only:
            return 0
        ensure_holdout_allowed(config, selected)
        if (audit_fn is None or llm is None) and not os.environ.get(
            "TRIALGUARD_LLM_API_KEY"
        ):
            print(
                "TRIALGUARD_LLM_API_KEY is not set (see .env.example); "
                "refusing to start before loading the embedder",
                file=sys.stderr,
            )
            return 2
    except BenchmarkRefused as exc:
        print(exc, file=sys.stderr)
        return 3 if isinstance(exc, EmptyBenchmarkError) else 2
    except (FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2

    owned_client = False
    try:
        if audit_fn is None:
            if config.baseline:
                from trialguard.baseline import audit_llm_only

                audit_fn = audit_llm_only
            else:
                from trialguard.pipeline import audit

                audit_fn = audit
        if client is None:
            import httpx

            client = httpx.Client(timeout=120.0)
            owned_client = True
        if llm is None:
            from trialguard.llm import OpenAICompatibleClient

            llm = OpenAICompatibleClient(client=client)
        if embedder is None and not config.baseline:
            from trialguard.embed import FastEmbedder

            embedder = FastEmbedder()

        result = run(
            config,
            audit_fn=audit_fn,
            client=client,
            llm=llm,
            embedder=embedder,
            argv=list(config.argv),
        )
    except BenchmarkRefused as exc:
        print(exc, file=sys.stderr)
        return 3 if isinstance(exc, EmptyBenchmarkError) else 2
    finally:
        if owned_client:
            client.close()

    print_markdown(result)
    print(f"\nwrote {config.out or default_out(config)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
