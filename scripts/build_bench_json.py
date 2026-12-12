"""Render trialguard/static/bench/results.json from committed benchmark result files.

    uv run python scripts/build_bench_json.py

The JSON is display-only: metrics are recomputed with the benchmark's own scoring
code (run_benchmark._metrics_block) over the committed files in bench/results/, so
this script never calls a model and never reads paper text. The dev section appears
only once both dev result files exist.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_benchmark  # noqa: E402

RESULTS_DIR = ROOT / "bench" / "results"
OUT_PATH = ROOT / "trialguard" / "static" / "bench" / "results.json"

HOLDOUT_FILES = ("holdout-fulltext.json", "holdout-fulltext-baseline.json")
DEV_FILES = ("dev-fulltext.json", "dev-fulltext-baseline.json")
ARMS = ("trialguard", "llm_only_baseline")
ARM_LABELS = {"trialguard": "TrialGuard", "llm_only_baseline": "LLM-only baseline"}


def _round(value: Any, digits: int = 3) -> Any:
    return None if value is None else round(float(value), digits)


def _short(sha: str | None) -> str:
    return (sha or "unknown")[:7]


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _arm(result: dict[str, Any], block: dict[str, Any]) -> dict[str, Any]:
    """One arm's comparison metrics plus its own run's stability, alignment and cost."""
    run_metrics = result["metrics"]
    return {
        "trials_scored": result["n_trials"],
        "outcome_macro_f1": _round(block["outcome"]["macro_f1"]),
        "novel_count_mae": _round(block["count_mae"]),
        "trial_balanced_accuracy": _round(block["trial"]["balanced_accuracy"]),
        "trial_mcc": _round(block["trial"]["mcc"]),
        "outcome_decision_stability": _round(result["stability"]["outcome_decisions"]),
        "trial_stability": _round(result["stability"]["trials"]),
        "quote_alignment": _round(run_metrics["alignment_rate"]),
        "usd_per_paper_per_run": _round(run_metrics["mean_usd_per_paper_per_run"], 5),
    }


def _per_class(blocks: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    categories = sorted(
        {category for block in blocks.values() for category in block["outcome"]["per_category"]}
    )
    rows: list[dict[str, Any]] = []
    for arm in ARMS:
        per_category = blocks[arm]["outcome"]["per_category"]
        for category in categories:
            score = per_category.get(category)
            rows.append(
                {
                    "arm": ARM_LABELS[arm],
                    "category": category,
                    "precision": _round(score["precision"]) if score else None,
                    "recall": _round(score["recall"]) if score else None,
                    "f1": _round(score["f1"]) if score else None,
                    "support": score["support"] if score else 0,
                    "predicted": score["predicted"] if score else 0,
                }
            )
    return rows


def _section(
    results_dir: Path, filenames: tuple[str, str], split: str, *, required: bool
) -> tuple[dict[str, Any] | None, list[str]]:
    paths = [results_dir / name for name in filenames]
    if not all(path.exists() for path in paths):
        if required:
            missing = ", ".join(path.name for path in paths if not path.exists())
            raise FileNotFoundError(f"missing required {split} result file(s): {missing}")
        return None, []
    trialguard, baseline = (_load(path) for path in paths)

    common = sorted(
        {row["nct_id"] for row in trialguard["per_trial"]}
        & {row["nct_id"] for row in baseline["per_trial"]}
    )
    if not common:
        if required:
            raise ValueError(f"{split}: the two result files share no scored trial")
        return None, []
    blocks = {
        arm: run_benchmark._metrics_block(
            [row for row in result["per_trial"] if row["nct_id"] in common]
        )
        for arm, result in (("trialguard", trialguard), ("llm_only_baseline", baseline))
    }
    if blocks["trialguard"]["outcome"]["n"] != blocks["llm_only_baseline"]["outcome"]["n"]:
        raise ValueError(f"{split}: the arms disagree on the number of scored outcomes")

    n_trials = len(common)
    n_outcomes = blocks["trialguard"]["outcome"]["n"]
    section: dict[str, Any] = {
        "comparison": f"Both arms rescored on the {n_trials} trials they both scored.",
        "source_commit": _short(trialguard["git_sha"]),
        "baseline_source_commit": _short(baseline["git_sha"]),
        "n_trials": n_trials,
        "n_outcome_decisions": n_outcomes,
        "scope": (
            f"Macro-F1, novel-count MAE and trial metrics are rescored on the {n_trials} "
            f"common trials; outcome-decision stability, trial stability, quote alignment "
            "and cost come from each arm's own scored run."
        ),
        "trialguard": _arm(trialguard, blocks["trialguard"]),
        "llm_only_baseline": _arm(baseline, blocks["llm_only_baseline"]),
        "per_class": _per_class(blocks),
    }
    if split == "holdout":
        trialguard_f1 = section["trialguard"]["outcome_macro_f1"]
        baseline_f1 = section["llm_only_baseline"]["outcome_macro_f1"]
        if baseline_f1 > trialguard_f1:
            section["note"] = (
                "On the holdout, the LLM-only baseline beats TrialGuard on outcome "
                f"accuracy (macro-F1 {baseline_f1:.3f} vs {trialguard_f1:.3f})."
            )
        else:
            section["note"] = (
                "On the holdout, TrialGuard scores at least as well as the LLM-only "
                f"baseline on outcome accuracy (macro-F1 {trialguard_f1:.3f} vs "
                f"{baseline_f1:.3f})."
            )
    else:
        section["note"] = "Dev set is used for tuning; the holdout is the held-out result."
    return section, [path.name for path in paths]


def build(results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    holdout, used = _section(results_dir, HOLDOUT_FILES, "holdout", required=True)
    data: dict[str, Any] = {
        "generated_by": "scripts/build_bench_json.py",
        "about": (
            "Outcome-switching benchmark results, rescored from the committed files in "
            "bench/results/. No paper text."
        ),
        "holdout": holdout,
        "inputs": sorted(used),
    }
    dev, dev_used = _section(results_dir, DEV_FILES, "dev", required=False)
    if dev is not None:
        data["dev"] = dev
        data["inputs"] = sorted(used + dev_used)
    return data


def render(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)

    text = render(build(args.results_dir))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_name(args.out.name + ".tmp")
    temp.write_bytes(text.encode("utf-8"))
    os.replace(temp, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
