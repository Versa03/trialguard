"""Reproducible TrialGuard benchmark: outcome F1, count MAE, MCC/balanced accuracy, stability, cost."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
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
HOLDOUT_LOCK_NAME = "HOLDOUT_LOCK"
MIN_HOLDOUT_N = 12
MIN_CI_N = 30

TRIALS_COLUMNS = {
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
    runs: int = 1
    baseline: bool = False
    out: Path | None = None
    force_holdout: bool = False
    bench_dir: Path = BENCH_DIR
    papers_dir: Path = PAPERS_DIR
    argv: tuple[str, ...] = field(default_factory=tuple)


def _label(value: Any) -> str:
    return str(getattr(value, "value", value))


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


def _select_trials(config: Config, trials: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        trial
        for trial in trials
        if trial.get("nct_id")
        and (config.split == "all" or trial.get("split") == config.split)
        and (not config.oa_only or trial.get("open_access") == "1")
    ]


def _holdout_lock_path(bench_dir: Path) -> Path:
    return bench_dir / "results" / HOLDOUT_LOCK_NAME


def _legacy_holdout_results(results_dir: Path) -> list[Path]:
    return sorted(results_dir.glob("holdout*.json")) if results_dir.exists() else []


def _includes_holdout(selected: list[dict[str, str]]) -> bool:
    return any(trial.get("split") == "holdout" for trial in selected)


def ensure_holdout_allowed(config: Config, selected: list[dict[str, str]]) -> None:
    """Refuse a second holdout run unless explicitly forced; any split that includes
    holdout trials is guarded, and the lock lives at a fixed path regardless of --out."""
    if not _includes_holdout(selected) or config.force_holdout:
        return
    lock = _holdout_lock_path(config.bench_dir)
    legacy = _legacy_holdout_results(config.bench_dir / "results")
    if lock.exists() or legacy:
        names = [lock.name] + [path.name for path in legacy]
        raise HoldoutLocked(
            "holdout already run "
            f"({', '.join(names)}); the holdout runs exactly once. "
            "Pass --i-know-holdout-is-final to rerun deliberately"
        )


def write_holdout_lock(
    config: Config, selected: list[dict[str, str]], split_hash: str | None
) -> dict[str, Any]:
    """Atomically record the one-shot holdout run *before* any audit starts."""
    payload: dict[str, Any] = {
        "git_sha": git_sha(),
        "split_hash": split_hash,
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "argv": list(config.argv),
        "force_holdout": config.force_holdout,
        "n_holdout_trials": sum(1 for trial in selected if trial.get("split") == "holdout"),
    }
    path = _holdout_lock_path(config.bench_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)
    return payload


def default_out(config: Config) -> Path:
    name = config.split
    if config.oa_only:
        name += "-oa"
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
        category = _label(decision.category)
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
        if category not in metrics.REGISTERED_CATEGORIES:
            raise GoldValidationError(
                f"row {row['_line']} ({nct_id} {row.get('registered_id')}): "
                f"gold_category {category!r} is not one of "
                f"{list(metrics.REGISTERED_CATEGORIES)}"
            )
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
    if trial.get("gold_discrepant") not in ("0", "1"):
        raise GoldValidationError(
            f"row {trial['_line']} ({nct_id}): gold_discrepant "
            f"{trial.get('gold_discrepant')!r} must be 0 or 1"
        )


def validate_config(
    config: Config,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], str | None]:
    """Preflight shared by main() and run(): refuse before spending or writing anything."""
    if config.runs < 1:
        raise ValueError("runs must be >= 1")
    trials = _read_csv(config.bench_dir / "gold_trials.csv", TRIALS_COLUMNS)
    outcomes_rows = _read_csv(config.bench_dir / "gold_outcomes.csv", OUTCOMES_COLUMNS)

    selected = _select_trials(config, trials)
    if not selected:
        raise EmptyBenchmarkError(
            f"no trials selected for split {config.split!r}"
            + (" (and --oa-only)" if config.oa_only else "")
            + f" in {config.bench_dir / 'gold_trials.csv'}"
        )
    recorded_hash = verify_split_hash(config, trials)

    outcomes_by_trial: dict[str, list[dict[str, str]]] = {}
    for row in outcomes_rows:
        outcomes_by_trial.setdefault(row["nct_id"], []).append(row)
    for trial in selected:
        _validate_trial_gold(trial, outcomes_by_trial.get(trial["nct_id"], []))
    return trials, outcomes_rows, selected, recorded_hash


def _pdf_for(trial: dict[str, str], config: Config) -> tuple[bytes | None, str | None]:
    if config.oa_only or trial.get("open_access") == "1":
        return None, None
    path = config.papers_dir / f"{trial['nct_id']}.pdf"
    if path.exists():
        return path.read_bytes(), None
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
    """Stability keys for every decision category plus each registered outcome's verdict."""
    keys = {
        f"{nct_id}:reg:{registered_id}": category
        for registered_id, category in _registered_predictions(decisions).items()
    }
    per_category: dict[str, int] = {}
    for decision in decisions:
        category = _label(decision.category)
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
        for outcome in record["registered"]:
            key = f"{nct_id}:{outcome['registered_id']}"
            gold_map[key] = outcome["gold"]
            if outcome["pred"] is not None:
                pred_map[key] = outcome["pred"]
        gold_counts[nct_id] = record["gold_counts"]
        pred_counts[nct_id] = record["pred_counts"]
        gold_discrepant[nct_id] = record["gold_discrepant"]
        pred_discrepant[nct_id] = record["pred_discrepant"]

    outcome_report = metrics.outcome_metrics(gold_map, pred_map)
    tn, fp, fn, tp = metrics.confusion(gold_discrepant, pred_discrepant)
    return {
        "n_trials": len(records),
        "outcome": {
            "n": outcome_report.n,
            "macro_f1": outcome_report.macro_f1,
            "per_category": {
                category: _category_json(score)
                for category, score in outcome_report.per_category.items()
            },
        },
        "count_mae": metrics.count_mae(gold_counts, pred_counts),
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
    ensure_holdout_allowed(config, selected)

    lock = (
        write_holdout_lock(config, selected, recorded_hash)
        if _includes_holdout(selected)
        else None
    )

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

    for trial in selected:
        nct_id = trial["nct_id"]
        outcomes = outcomes_by_trial.get(nct_id, [])
        pdf, pdf_problem = _pdf_for(trial, config)
        if pdf_problem:
            skipped.append({"nct_id": nct_id, "reason": pdf_problem})
            continue

        results: list[Any] = []
        for attempt in range(config.runs):
            try:
                result = audit_fn(nct_id, client=client, llm=llm, embedder=embedder, pdf=pdf)
            except Exception as exc:
                _record_usage(usages, exc)
                skipped.append(
                    {"nct_id": nct_id, "reason": f"audit failed on run {attempt + 1}: {exc}"}
                )
                break
            _record_usage(usages, result)
            results.append(result)
        if not results:
            continue

        first = results[0]
        flags = _drift_flags(first)
        registered = _registered_predictions(first.decisions)

        if _label(first.paper_source) == "abstract_only":
            abstract_only.append(
                {
                    "nct_id": nct_id,
                    "journal": trial.get("journal", ""),
                    "gold_discrepant": trial["gold_discrepant"] == "1",
                    "pred_discrepant": bool(first.discrepant),
                    "registered": [
                        {"registered_id": row["registered_id"], "gold": row["gold_category"],
                         "pred": registered.get(row["registered_id"])}
                        for row in outcomes
                    ],
                    "gold_counts": _gold_counts(trial, outcomes),
                    "pred_counts": _predicted_counts(first.decisions, registered),
                    "note": "abstract_only suppresses MISSING_*; excluded from headline",
                }
            )
            continue

        for index, result in enumerate(results):
            run_outcome_maps[index].update(_outcome_keys(nct_id, result.decisions))
            run_trial_maps[index][nct_id] = "DISCREPANT" if result.discrepant else "CONSISTENT"

        aligned_flags.extend(bool(getattr(item, "aligned", False)) for item in first.reported)
        record: dict[str, Any] = {
            "nct_id": nct_id,
            "journal": trial.get("journal", ""),
            "paper_source": _label(first.paper_source),
            "gold_discrepant": trial["gold_discrepant"] == "1",
            "pred_discrepant": bool(first.discrepant),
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
            "pred_counts": _predicted_counts(first.decisions, registered),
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
    n_trials = len(per_trial)
    n_papers_audited = n_trials + len(abstract_only)
    result: dict[str, Any] = {
        "config": {
            "split": config.split,
            "oa_only": config.oa_only,
            "runs": config.runs,
            "baseline": config.baseline,
            "force_holdout": config.force_holdout,
            "argv": list(config.argv),
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(),
        "split_hash": recorded_hash,
        "holdout_lock": lock,
        "n_trials": n_trials,
        "n_outcome_decisions": headline["outcome"]["n"],
        "n_drift_flagged": len(drift_flagged),
        "n_abstract_only": len(abstract_only),
        "metrics": {
            **headline,
            "stability": outcome_stability,
            "trial_stability": trial_stability,
            "alignment_rate": metrics.alignment_rate(aligned_flags),
            "n_quotes": len(aligned_flags),
            "cost": metrics.cost_metrics(usages),
            "total_usd": total_usd,
            "mean_usd_per_paper_per_run": total_usd / (n_papers_audited * config.runs),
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
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _fmt_class(value: float | None, digits: int = 3) -> str:
    return "n/a (single-class gold)" if value is None else f"{value:.{digits}f}"


def _print_metrics(block: dict[str, Any]) -> None:
    trial = block["trial"]
    print(f"| N trials | {block['n_trials']} |")
    print(f"| Outcome decisions | {block['outcome']['n']} |")
    print(f"| Outcome macro-F1 | {_fmt(block['outcome']['macro_f1'])} |")
    print(f"| Count MAE | {_fmt(block['count_mae'])} |")
    print(f"| Balanced accuracy | {_fmt_class(trial['balanced_accuracy'])} |")
    print(f"| MCC | {_fmt_class(trial['mcc'])} |")


def print_markdown(result: dict[str, Any]) -> None:
    metrics_json = result["metrics"]
    print("| Metric | Value |")
    print("| --- | --- |")
    _print_metrics(metrics_json)
    print(f"| Stability ({result['config']['runs']} runs) | {_fmt(metrics_json['stability'])} |")
    print(
        f"| Trial-level stability ({result['config']['runs']} runs) "
        f"| {_fmt(metrics_json['trial_stability'])} |"
    )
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "holdout", "all"), default="dev")
    parser.add_argument("--oa-only", action="store_true", help="only open-access trials (no PDFs)")
    parser.add_argument("--runs", type=int, default=1, help="repeat each audit K times for stability")
    parser.add_argument("--baseline", action="store_true", help="use the LLM-only baseline")
    parser.add_argument("--out", type=Path, default=None)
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
    config = Config(
        split=args.split,
        oa_only=args.oa_only,
        runs=args.runs,
        baseline=args.baseline,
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
        validate_config(config)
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
