import csv
import hashlib
import json
from pathlib import Path

import pytest

import run_benchmark as runner
from bench.make_template import (
    OUTCOMES_HEADER,
    TRIALS_HEADER,
    parse_ctgov_study,
    parse_europepmc,
    prefill,
)
from bench.split import assign_splits, split_hash
from trialguard.models import (
    AlignedOutcome,
    AuditResult,
    Category,
    Decision,
    DriftFlag,
    ExtractedOutcome,
    RegistryRecord,
    ResolvedIds,
    Usage,
)

FIXTURES = Path(__file__).parent / "fixtures" / "bench"


def _study() -> dict:
    return json.loads((FIXTURES / "ctgov_study.json").read_text(encoding="utf-8"))


def _europe() -> dict:
    return json.loads((FIXTURES / "europepmc.json").read_text(encoding="utf-8"))


def test_parse_ctgov_fixture_prefers_result_reference() -> None:
    parsed = parse_ctgov_study(_study())
    assert parsed["nct_id"] == "NCT00000001"
    assert parsed["pmid"] == "22222222"
    assert [row["registered_id"] for row in parsed["outcomes"]] == ["P1", "P2", "S1"]
    assert [row["role"] for row in parsed["outcomes"]] == ["primary", "primary", "secondary"]
    assert parsed["outcomes"][0]["measure"] == "All-cause mortality"
    assert parsed["outcomes"][1]["time_frame"] == "24 months"


def test_parse_europepmc_fixture() -> None:
    assert parse_europepmc(_europe()) == {
        "pmid": "22222222",
        "pmcid": "PMC999999",
        "doi": "10.1000/example",
        "journal": "Trials",
        "pub_date": "2019-11-01",
        "open_access": "1",
    }
    empty = parse_europepmc({"resultList": {"result": []}})
    assert empty["open_access"] == "0"
    assert empty["pmid"] == ""


def test_prefill_appends_blank_labels_and_is_idempotent(tmp_path: Path) -> None:
    added = prefill(
        ["NCT00000001"],
        split="dev",
        source="compare",
        bench_dir=tmp_path,
        client=object(),
        fetch_study_fn=lambda client, nct: _study(),
        fetch_europepmc_fn=lambda client, pmid: parse_europepmc(_europe()),
    )
    assert added == ["NCT00000001"]

    trials = list(csv.DictReader((tmp_path / "gold_trials.csv").open(encoding="utf-8")))
    assert len(trials) == 1
    assert trials[0]["split"] == "dev"
    assert trials[0]["open_access"] == "1"
    assert trials[0]["pmid"] == "22222222"
    assert trials[0]["gold_discrepant"] == ""
    assert trials[0]["gold_new_primary"] == ""

    outcomes = list(csv.DictReader((tmp_path / "gold_outcomes.csv").open(encoding="utf-8")))
    assert [row["registered_id"] for row in outcomes] == ["P1", "P2", "S1"]
    assert all(row["gold_category"] == "" for row in outcomes)

    again = prefill(
        ["NCT00000001"],
        split="dev",
        source="compare",
        bench_dir=tmp_path,
        client=object(),
        fetch_study_fn=lambda client, nct: _study(),
        fetch_europepmc_fn=lambda client, pmid: parse_europepmc(_europe()),
    )
    assert again == []
    assert len(list(csv.DictReader((tmp_path / "gold_trials.csv").open(encoding="utf-8")))) == 1
    assert len(list(csv.DictReader((tmp_path / "gold_outcomes.csv").open(encoding="utf-8")))) == 3


def _trial(nct_id: str, journal: str = "J") -> dict[str, str]:
    return {"nct_id": nct_id, "journal": journal, "split": ""}


def test_split_is_deterministic_and_stratified_by_journal() -> None:
    rows = [_trial(f"NCT{i:08d}") for i in range(10)]
    assign_splits(rows)
    assert sum(row["split"] == "dev" for row in rows) == 4

    repeat = [_trial(f"NCT{i:08d}") for i in range(10)]
    assign_splits(repeat)
    assert [(row["nct_id"], row["split"]) for row in rows] == [
        (row["nct_id"], row["split"]) for row in repeat
    ]

    two_journals = [_trial(f"NCT{i:08d}", "A") for i in range(5)] + [
        _trial(f"NCT{i + 100:08d}", "B") for i in range(5)
    ]
    assign_splits(two_journals)
    for journal in ("A", "B"):
        assert sum(row["split"] == "dev" for row in two_journals if row["journal"] == journal) == 2


def test_split_hash_covers_sorted_nct_split_lines() -> None:
    rows = [_trial("NCT2"), _trial("NCT1")]
    assign_splits(rows)
    expected_lines = "".join(
        f"{row['nct_id']},{row['split']}\n" for row in sorted(rows, key=lambda row: row["nct_id"])
    )
    assert split_hash(rows) == hashlib.sha256(expected_lines.encode()).hexdigest()


def _trial_row(
    nct_id: str,
    *,
    split: str = "dev",
    open_access: str = "1",
    new_primary: str = "0",
    new_secondary: str = "0",
    discrepant: str = "0",
) -> dict[str, str]:
    return {
        "nct_id": nct_id,
        "pmid": "",
        "pmcid": "",
        "doi": "",
        "journal": "J",
        "pub_date": "",
        "split": split,
        "open_access": open_access,
        "source": "compare",
        "gold_new_primary": new_primary,
        "gold_new_secondary": new_secondary,
        "gold_discrepant": discrepant,
        "notes": "",
    }


def _outcome_row(nct_id: str, registered_id: str, role: str, category: str) -> dict[str, str]:
    return {
        "nct_id": nct_id,
        "registered_id": registered_id,
        "role": role,
        "registered_measure": registered_id,
        "registered_time_frame": "",
        "gold_category": category,
        "notes": "",
    }


def _decision(
    category: str,
    registered_id: str | None = None,
    reported_index: int | None = None,
    major: bool = False,
) -> Decision:
    return Decision(
        category=Category(category),
        major=major,
        registered_id=registered_id,
        reported_index=reported_index,
    )


def _result(nct_id: str, decisions: list[Decision], *, discrepant: bool, drift: bool = False) -> AuditResult:
    flags = (DriftFlag.REGISTRY_UPDATED_AFTER_PUBLICATION,) if drift else ()
    return AuditResult(
        ids=ResolvedIds(nct_id=nct_id),
        registry=RegistryRecord(nct_id=nct_id, title="t", outcomes=(), drift_flags=flags),
        paper_source="oa_xml",
        reported=(
            AlignedOutcome(
                outcome=ExtractedOutcome(measure="x", quote="x", section="results"),
                quote_score=99.0,
                quote_start=0,
                quote_end=1,
            ),
        ),
        decisions=tuple(decisions),
        discrepant=discrepant,
        usage=Usage(input_tokens=100, output_tokens=50, usd=0.002),
    )


def _write_gold(
    bench_dir: Path, trials: list[dict[str, str]], outcomes: list[dict[str, str]]
) -> None:
    bench_dir.mkdir(parents=True, exist_ok=True)
    with (bench_dir / "gold_trials.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRIALS_HEADER)
        writer.writeheader()
        writer.writerows(trials)
    with (bench_dir / "gold_outcomes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTCOMES_HEADER)
        writer.writeheader()
        writer.writerows(outcomes)


def test_runner_end_to_end_with_fake_audit(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [
            _trial_row("NCT1", discrepant="1", new_primary="1"),
            _trial_row("NCT2"),
        ],
        [
            _outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT"),
            _outcome_row("NCT1", "S1", "secondary", "MISSING_SECONDARY"),
            _outcome_row("NCT2", "P1", "primary", "MATCHED_EXACT"),
            _outcome_row("NCT2", "S1", "secondary", "MATCHED_EXACT"),
        ],
    )
    results = {
        "NCT1": _result(
            "NCT1",
            [
                _decision("MATCHED_EXACT", "P1"),
                _decision("MISSING_SECONDARY", "S1"),
                _decision("NEW_PRIMARY", reported_index=0, major=True),
            ],
            discrepant=True,
        ),
        "NCT2": _result(
            "NCT2",
            [_decision("MATCHED_EXACT", "P1"), _decision("MATCHED_EXACT", "S1")],
            discrepant=False,
        ),
    }
    calls: list[tuple[str, bytes | None]] = []

    def fake_audit(nct, *, client, llm, embedder, pdf=None):
        calls.append((nct, pdf))
        return results[nct]

    out = tmp_path / "out.json"
    config = runner.Config(split="dev", runs=2, out=out, bench_dir=tmp_path)
    result = runner.run(
        config, audit_fn=fake_audit, client=object(), llm=object(), embedder=object()
    )

    assert len(calls) == 4
    assert result["n_trials"] == 2
    assert result["n_outcome_decisions"] == 4
    assert {"config", "git_sha", "split_hash", "n_trials", "metrics", "per_trial"} <= set(result)
    metrics = result["metrics"]
    assert metrics["outcome"]["macro_f1"] == pytest.approx(1.0)
    assert metrics["count_mae"] == 0.0
    assert metrics["trial"]["balanced_accuracy"] == 1.0
    assert metrics["trial"]["mcc"] == pytest.approx(1.0)
    assert metrics["stability"] == 1.0
    assert metrics["alignment_rate"] == 1.0
    assert metrics["cost"]["mean_usd"] == pytest.approx(0.002)
    assert len(result["per_trial"]) == 2

    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["n_trials"] == 2
    assert saved["config"]["split"] == "dev"


def test_main_prints_markdown_table_with_n(tmp_path: Path, capsys) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1")],
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
    )
    out = tmp_path / "cli.json"
    rc = runner.main(
        ["--split", "dev", "--bench-dir", str(tmp_path), "--out", str(out)],
        audit_fn=lambda nct, *, client, llm, embedder, pdf=None: _result(
            nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False
        ),
        client=object(),
        llm=object(),
        embedder=object(),
    )
    captured = capsys.readouterr().out
    assert rc == 0
    assert "| N trials | 1 |" in captured
    assert out.exists()


def test_holdout_runs_exactly_once_unless_forced(tmp_path: Path) -> None:
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "holdout.json").write_text("{}", encoding="utf-8")

    locked = runner.Config(split="holdout", bench_dir=tmp_path)
    with pytest.raises(runner.HoldoutLocked):
        runner.run(locked, audit_fn=lambda *args, **kwargs: None, client=None, llm=None, embedder=None)

    rc = runner.main(
        ["--split", "holdout", "--bench-dir", str(tmp_path)],
        audit_fn=lambda *args, **kwargs: None,
        client=None,
        llm=None,
        embedder=None,
    )
    assert rc == 2

    _write_gold(
        tmp_path,
        [_trial_row("NCT9", split="holdout")],
        [_outcome_row("NCT9", "P1", "primary", "MATCHED_EXACT")],
    )
    forced = runner.Config(
        split="holdout", bench_dir=tmp_path, force_holdout=True, out=tmp_path / "forced.json"
    )
    result = runner.run(
        forced,
        audit_fn=lambda nct, *, client, llm, embedder, pdf=None: _result(
            nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False
        ),
        client=None,
        llm=None,
        embedder=None,
    )
    assert result["n_trials"] == 1


def test_registry_drift_trials_are_reported_separately(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1"), _trial_row("NCT2")],
        [
            _outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT"),
            _outcome_row("NCT2", "P1", "primary", "MATCHED_EXACT"),
        ],
    )
    results = {
        "NCT1": _result("NCT1", [_decision("MATCHED_EXACT", "P1")], discrepant=False),
        "NCT2": _result(
            "NCT2", [_decision("MATCHED_EXACT", "P1")], discrepant=False, drift=True
        ),
    }
    result = runner.run(
        runner.Config(split="dev", out=tmp_path / "out.json", bench_dir=tmp_path),
        audit_fn=lambda nct, *, client, llm, embedder, pdf=None: results[nct],
        client=None,
        llm=None,
        embedder=None,
    )
    assert result["n_trials"] == 1
    assert result["n_drift_excluded"] == 1
    assert result["excluded_drift"][0]["nct_id"] == "NCT2"
    assert result["excluded_drift"][0]["drift_flags"] == ["REGISTRY_UPDATED_AFTER_PUBLICATION"]
    assert result["metrics"]["outcome"]["n"] == 1


def test_oa_only_filters_and_missing_pdf_is_skipped(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", open_access="1"), _trial_row("NCT2", open_access="0")],
        [
            _outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT"),
            _outcome_row("NCT2", "P1", "primary", "MATCHED_EXACT"),
        ],
    )
    fake = lambda nct, *, client, llm, embedder, pdf=None: _result(  # noqa: E731
        nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False
    )

    oa = runner.run(
        runner.Config(
            split="dev", oa_only=True, out=tmp_path / "oa.json", bench_dir=tmp_path
        ),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    assert oa["n_trials"] == 1
    assert oa["skipped"] == []

    full = runner.run(
        runner.Config(
            split="dev",
            out=tmp_path / "full.json",
            bench_dir=tmp_path,
            papers_dir=tmp_path / "papers",
        ),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    assert full["n_trials"] == 1
    assert full["skipped"][0]["nct_id"] == "NCT2"
    assert "no PDF" in full["skipped"][0]["reason"]


def test_default_results_names() -> None:
    assert runner.default_out(runner.Config(split="holdout")).name == "holdout.json"
    assert runner.default_out(runner.Config(split="dev", oa_only=True)).name == "dev-oa.json"
    assert runner.default_out(runner.Config(split="dev", baseline=True)).name == "dev-baseline.json"
