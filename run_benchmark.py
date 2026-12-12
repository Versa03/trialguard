"""Reproducible TrialGuard benchmark: outcome F1, count MAE, MCC/balanced accuracy, stability, cost."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from trialguard import metrics

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ROOT / "bench"
PAPERS_DIR = ROOT / "data" / "papers"

DRIFT_AFTER_PUBLICATION = "REGISTRY_UPDATED_AFTER_PUBLICATION"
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


class HoldoutLocked(RuntimeError):
    """The holdout split has already been run and may not be run again."""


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


def _label(value: Any) -> str:
    return str(getattr(value, "value", value))


def _read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"missing gold file: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        return list(reader)


def _holdout_results(results_dir: Path) -> list[Path]:
    return sorted(results_dir.glob("holdout*.json")) if results_dir.exists() else []


def ensure_holdout_allowed(config: Config) -> None:
    if config.split != "holdout" or config.force_holdout:
        return
    existing = _holdout_results(config.bench_dir / "results")
    if existing:
        raise HoldoutLocked(
            "holdout results already exist "
            f"({', '.join(path.name for path in existing)}); "
            "pass --i-know-holdout-is-final to rerun deliberately"
        )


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


def _predicted_counts(decisions: Any, registered: dict[str, str]) -> dict[str, int]:
    counts = metrics.category_counts(registered.values())
    seen: set[tuple[str, int | None]] = set()
    for decision in decisions:
        category = _label(decision.category)
        if decision.registered_id is not None or category not in ("NEW_PRIMARY", "NEW_SECONDARY"):
            continue
        key = (category, decision.reported_index)
        if key not in seen:
            seen.add(key)
            counts[category] += 1
    return counts


def _gold_counts(trial: dict[str, str], outcomes: list[dict[str, str]]) -> dict[str, int]:
    counts = metrics.category_counts(row["gold_category"] for row in outcomes)
    counts["NEW_PRIMARY"] = int(trial["gold_new_primary"])
    counts["NEW_SECONDARY"] = int(trial["gold_new_secondary"])
    return counts


def _gold_problem(trial: dict[str, str], outcomes: list[dict[str, str]]) -> str | None:
    if not outcomes:
        return "no registered outcomes in gold_outcomes.csv"
    unfilled = [row["registered_id"] for row in outcomes if not row["gold_category"]]
    if unfilled:
        return f"unfilled gold_category for {','.join(unfilled)}"
    if trial.get("gold_discrepant") not in ("0", "1"):
        return "gold_discrepant must be 0 or 1"
    for column in ("gold_new_primary", "gold_new_secondary"):
        try:
            int(trial[column])
        except (KeyError, ValueError):
            return f"{column} must be an integer"
    return None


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


def run(
    config: Config,
    *,
    audit_fn: Callable[..., Any],
    client: Any,
    llm: Any,
    embedder: Any,
) -> dict[str, Any]:
    ensure_holdout_allowed(config)
    if config.runs < 1:
        raise ValueError("runs must be >= 1")

    trials = _read_csv(config.bench_dir / "gold_trials.csv", TRIALS_COLUMNS)
    outcomes_rows = _read_csv(config.bench_dir / "gold_outcomes.csv", OUTCOMES_COLUMNS)
    outcomes_by_trial: dict[str, list[dict[str, str]]] = {}
    for row in outcomes_rows:
        outcomes_by_trial.setdefault(row["nct_id"], []).append(row)

    selected = [
        trial
        for trial in trials
        if trial.get("nct_id")
        and (config.split == "all" or trial.get("split") == config.split)
        and (not config.oa_only or trial.get("open_access") == "1")
    ]

    gold_outcome_map: dict[str, str] = {}
    pred_outcome_map: dict[str, str] = {}
    gold_counts: dict[str, dict[str, int]] = {}
    pred_counts: dict[str, dict[str, int]] = {}
    gold_discrepant: dict[str, bool] = {}
    pred_discrepant: dict[str, bool] = {}
    usages: list[Any] = []
    aligned_flags: list[bool] = []
    per_trial: list[dict[str, Any]] = []
    drift_excluded: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    run_maps: list[dict[str, str]] = [{} for _ in range(config.runs)]

    for trial in selected:
        nct_id = trial["nct_id"]
        outcomes = outcomes_by_trial.get(nct_id, [])
        problem = _gold_problem(trial, outcomes)
        if problem:
            skipped.append({"nct_id": nct_id, "reason": problem})
            continue
        pdf, pdf_problem = _pdf_for(trial, config)
        if pdf_problem:
            skipped.append({"nct_id": nct_id, "reason": pdf_problem})
            continue

        try:
            first = audit_fn(nct_id, client=client, llm=llm, embedder=embedder, pdf=pdf)
        except Exception as exc:  # one bad paper should not lose the whole run
            skipped.append({"nct_id": nct_id, "reason": f"audit failed: {exc}"})
            continue

        flags = _drift_flags(first)
        if DRIFT_AFTER_PUBLICATION in flags:
            drift_excluded.append(
                {
                    "nct_id": nct_id,
                    "drift_flags": flags,
                    "paper_source": _label(first.paper_source),
                    "pred_discrepant": bool(first.discrepant),
                }
            )
            continue

        results: list[Any] = [first]
        try:
            for _ in range(config.runs - 1):
                results.append(
                    audit_fn(nct_id, client=client, llm=llm, embedder=embedder, pdf=pdf)
                )
        except Exception as exc:
            skipped.append({"nct_id": nct_id, "reason": f"audit failed on repeat run: {exc}"})
            continue

        registered = _registered_predictions(first.decisions)
        counts = _predicted_counts(first.decisions, registered)
        gold_counts[nct_id] = _gold_counts(trial, outcomes)
        pred_counts[nct_id] = counts
        gold_discrepant[nct_id] = trial["gold_discrepant"] == "1"
        pred_discrepant[nct_id] = bool(first.discrepant)
        usages.append(first.usage)
        aligned_flags.extend(bool(getattr(item, "aligned", False)) for item in first.reported)

        trial_outcomes = []
        for row in outcomes:
            registered_id = row["registered_id"]
            key = f"{nct_id}:{registered_id}"
            gold_outcome_map[key] = row["gold_category"]
            if registered_id in registered:
                pred_outcome_map[key] = registered[registered_id]
            trial_outcomes.append(
                {
                    "registered_id": registered_id,
                    "gold": row["gold_category"],
                    "pred": registered.get(registered_id),
                }
            )

        for index, result in enumerate(results):
            run_registered = _registered_predictions(result.decisions)
            run_maps[index].update(
                {f"{nct_id}:{registered_id}": category for registered_id, category in run_registered.items()}
            )

        per_trial.append(
            {
                "nct_id": nct_id,
                "journal": trial.get("journal", ""),
                "paper_source": _label(first.paper_source),
                "gold_discrepant": gold_discrepant[nct_id],
                "pred_discrepant": pred_discrepant[nct_id],
                "drift_flags": flags,
                "registered": trial_outcomes,
                "gold_counts": gold_counts[nct_id],
                "pred_counts": counts,
                "usage": _usage_json(first.usage),
            }
        )

    outcome_report = metrics.outcome_metrics(gold_outcome_map, pred_outcome_map)
    tn, fp, fn, tp = metrics.confusion(gold_discrepant, pred_discrepant)
    n_trials = len(per_trial)
    raw_accuracy = (tp + tn) / n_trials if n_trials else 0.0
    total_usd = sum(float(getattr(usage, "usd", 0.0)) for usage in usages)
    total_input_tokens = sum(int(getattr(usage, "input_tokens", 0)) for usage in usages)
    total_output_tokens = sum(int(getattr(usage, "output_tokens", 0)) for usage in usages)

    result: dict[str, Any] = {
        "config": {
            "split": config.split,
            "oa_only": config.oa_only,
            "runs": config.runs,
            "baseline": config.baseline,
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(),
        "split_hash": split_hash(config.bench_dir),
        "n_trials": n_trials,
        "n_outcome_decisions": len(gold_outcome_map),
        "n_drift_excluded": len(drift_excluded),
        "metrics": {
            "outcome": {
                "n": outcome_report.n,
                "macro_f1": outcome_report.macro_f1,
                "per_category": {
                    category: asdict(score)
                    for category, score in outcome_report.per_category.items()
                },
            },
            "count_mae": metrics.count_mae(gold_counts, pred_counts),
            "trial": {
                "n": n_trials,
                "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
                "balanced_accuracy": metrics.balanced_accuracy(gold_discrepant, pred_discrepant),
                "mcc": metrics.mcc(gold_discrepant, pred_discrepant),
                "raw_accuracy": raw_accuracy,
            },
            "stability": metrics.stability(run_maps) if config.runs > 1 else None,
            "alignment_rate": metrics.alignment_rate(aligned_flags),
            "cost": metrics.cost_metrics(usages),
            "total_usd": total_usd,
        },
        "usage": {
            "total_usd": total_usd,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
        },
        "per_trial": per_trial,
        "excluded_drift": drift_excluded,
        "skipped": skipped,
    }

    out_path = config.out or default_out(config)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def print_markdown(result: dict[str, Any]) -> None:
    metrics_json = result["metrics"]
    trial = metrics_json["trial"]
    print("| Metric | Value |")
    print("| --- | --- |")
    print(f"| N trials | {result['n_trials']} |")
    print(f"| Outcome decisions | {result['n_outcome_decisions']} |")
    print(f"| Outcome macro-F1 | {_fmt(metrics_json['outcome']['macro_f1'])} |")
    print(f"| Count MAE | {_fmt(metrics_json['count_mae'])} |")
    print(f"| Balanced accuracy | {_fmt(trial['balanced_accuracy'])} |")
    print(f"| MCC | {_fmt(trial['mcc'])} |")
    print(f"| Stability ({result['config']['runs']} runs) | {_fmt(metrics_json['stability'])} |")
    print(f"| Quote alignment rate | {_fmt(metrics_json['alignment_rate'])} |")
    print(f"| Mean USD / paper | {_fmt(metrics_json['cost']['mean_usd'], 5)} |")
    print(f"| Mean tokens / paper | {_fmt(metrics_json['cost']['mean_tokens'], 1)} |")
    print(f"| Drift trials excluded | {result['n_drift_excluded']} |")

    per_category = metrics_json["outcome"]["per_category"]
    if per_category:
        print("\n| Category | Precision | Recall | F1 | Support |")
        print("| --- | --- | --- | --- | --- |")
        for category, score in sorted(per_category.items()):
            print(
                f"| {category} | {_fmt(score['precision'])} | {_fmt(score['recall'])} "
                f"| {_fmt(score['f1'])} | {score['support']} |"
            )

    if result["excluded_drift"]:
        print("\n### Registry changed after publication (excluded from headline)")
        print("| NCT | Flags | Predicted discrepant |")
        print("| --- | --- | --- |")
        for row in result["excluded_drift"]:
            print(f"| {row['nct_id']} | {', '.join(row['drift_flags'])} | {row['pred_discrepant']} |")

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
    )
    try:
        ensure_holdout_allowed(config)
    except HoldoutLocked as exc:
        print(exc, file=sys.stderr)
        return 2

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
    if llm is None:
        from trialguard.llm import OpenAICompatibleClient

        llm = OpenAICompatibleClient(client=client)
    if embedder is None:
        from trialguard.embed import FastEmbedder

        embedder = FastEmbedder()

    result = run(config, audit_fn=audit_fn, client=client, llm=llm, embedder=embedder)
    print_markdown(result)
    print(f"\nwrote {config.out or default_out(config)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
