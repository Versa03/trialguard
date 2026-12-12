"""Score two benchmark result files on only the trials both of them scored.

    uv run python scripts/compare_common_trials.py A.json B.json

A run that loses trials to upstream failures cannot be compared with a full
run trial-for-trial; this rescoring uses the benchmark's own metrics code.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_benchmark  # noqa: E402


def main(paths: list[str]) -> int:
    results = {Path(p).stem: json.loads(Path(p).read_text(encoding="utf-8")) for p in paths}
    common = set.intersection(*({r["nct_id"] for r in res["per_trial"]} for res in results.values()))
    print(f"Common scored trials (N = {len(common)}): {', '.join(sorted(common))}\n")
    print("| Metric | " + " | ".join(results) + " |")
    print("| --- |" + " --- |" * len(results))
    blocks = {
        name: run_benchmark._metrics_block([r for r in res["per_trial"] if r["nct_id"] in common])
        for name, res in results.items()
    }
    rows = [
        ("Outcome decisions", lambda b: b["outcome"]["n"]),
        ("Outcome macro-F1", lambda b: f"{b['outcome']['macro_f1']:.3f}"),
        ("Novel-count MAE", lambda b: f"{b['count_mae']:.3f}"),
        ("Trial balanced accuracy", lambda b: b["trial"].get("balanced_accuracy")),
        ("Trial MCC", lambda b: b["trial"].get("mcc")),
    ]
    for label, get in rows:
        print(f"| {label} | " + " | ".join(str(get(b)) for b in blocks.values()) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
