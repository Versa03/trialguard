import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "bench" / "results"
SCRIPT = ROOT / "scripts" / "build_bench_json.py"
COMMITTED = ROOT / "trialguard" / "static" / "bench" / "results.json"
HOLDOUT_FILES = ("holdout-fulltext.json", "holdout-fulltext-baseline.json")
DEV_FILES = ("dev-fulltext.json", "dev-fulltext-baseline.json")


def _committed() -> dict:
    return json.loads(COMMITTED.read_text(encoding="utf-8"))


def _copy(tmp_path: Path, names) -> None:
    for name in names:
        (tmp_path / name).write_bytes((RESULTS_DIR / name).read_bytes())


def _module():
    spec = importlib.util.spec_from_file_location("build_bench_json", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_committed_json_matches_a_fresh_run(tmp_path: Path) -> None:
    """The committed file is exactly what the script emits for its declared inputs."""
    declared = _committed()["inputs"]
    _copy(tmp_path, declared)
    out = tmp_path / "results.json"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--results-dir", str(tmp_path), "--out", str(out)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    assert out.read_bytes() == COMMITTED.read_bytes()


def test_committed_json_has_the_keys_the_ui_renders() -> None:
    data = _committed()
    assert {"about", "holdout", "inputs"} <= data.keys()
    holdout = data["holdout"]
    assert {
        "source_commit",
        "n_trials",
        "n_outcome_decisions",
        "trialguard",
        "llm_only_baseline",
        "per_class",
        "note",
    } <= holdout.keys()

    for arm in ("trialguard", "llm_only_baseline"):
        assert {
            "trials_scored",
            "outcome_macro_f1",
            "novel_count_mae",
            "trial_balanced_accuracy",
            "trial_mcc",
            "outcome_decision_stability",
            "trial_stability",
            "quote_alignment",
            "usd_per_paper_per_run",
        } <= holdout[arm].keys()

    for row in holdout["per_class"]:
        assert {"arm", "category", "precision", "recall", "f1", "support", "predicted"} <= row.keys()

    assert {row["arm"] for row in holdout["per_class"]} == {"TrialGuard", "LLM-only baseline"}


def test_committed_json_reports_the_readme_holdout_numbers() -> None:
    holdout = _committed()["holdout"]
    trialguard = holdout["trialguard"]
    baseline = holdout["llm_only_baseline"]

    assert holdout["source_commit"] == "811e431"
    assert holdout["n_trials"] == 8
    assert holdout["n_outcome_decisions"] == 21
    assert trialguard["outcome_macro_f1"] == 0.596
    assert baseline["outcome_macro_f1"] == 0.771
    assert round(trialguard["novel_count_mae"], 1) == 10.0
    assert round(baseline["novel_count_mae"], 1) == 5.1
    assert trialguard["trial_balanced_accuracy"] == 1.0
    assert baseline["trial_balanced_accuracy"] == 1.0
    assert trialguard["usd_per_paper_per_run"] > 0
    assert baseline["usd_per_paper_per_run"] > 0
    assert "baseline beats TrialGuard on outcome accuracy" in holdout["note"]


def test_build_omits_dev_when_its_files_are_absent(tmp_path: Path) -> None:
    _copy(tmp_path, HOLDOUT_FILES)
    data = _module().build(tmp_path)
    assert "dev" not in data
    assert data["inputs"] == sorted(HOLDOUT_FILES)


def test_build_omits_dev_when_only_one_file_exists(tmp_path: Path) -> None:
    _copy(tmp_path, HOLDOUT_FILES)
    (tmp_path / DEV_FILES[0]).write_bytes((RESULTS_DIR / HOLDOUT_FILES[0]).read_bytes())
    assert "dev" not in _module().build(tmp_path)


def test_build_uses_dev_when_both_files_exist(tmp_path: Path) -> None:
    # Copies stand in for the dev pair; the pickup rule only needs a matching pair.
    _copy(tmp_path, HOLDOUT_FILES)
    for source, name in zip(HOLDOUT_FILES, DEV_FILES):
        (tmp_path / name).write_bytes((RESULTS_DIR / source).read_bytes())
    data = _module().build(tmp_path)
    assert data["dev"]["n_trials"] == 8
    assert data["inputs"] == sorted(HOLDOUT_FILES + DEV_FILES)


def test_json_contains_no_paper_text_or_quotes() -> None:
    def keys(node):
        if isinstance(node, dict):
            for key, value in node.items():
                yield key
                yield from keys(value)
        elif isinstance(node, list):
            for value in node:
                yield from keys(value)

    assert {key for key in keys(_committed()) if "quote" in key} == {"quote_alignment"}


def test_app_serves_the_generated_bench_results(client) -> None:
    response = client.get("/static/bench/results.json")
    assert response.status_code == 200
    assert response.json()["holdout"]["n_trials"] == 8
