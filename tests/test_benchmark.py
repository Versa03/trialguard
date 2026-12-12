import contextlib
import csv
import hashlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import run_benchmark as runner
from bench import make_template as mt
from bench.make_template import (
    OUTCOMES_HEADER,
    TRIALS_HEADER,
    PrefillReport,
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


# --- make_template -------------------------------------------------------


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


def _transport_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_prefill_fetches_through_mocktransport_with_targeted_query(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if "clinicaltrials.gov" in str(request.url):
            return httpx.Response(200, json=_study())
        return httpx.Response(200, json=_europe())

    report = prefill(
        ["NCT00000001"], source="compare", bench_dir=tmp_path, client=_transport_client(handler)
    )
    assert report.added == ["NCT00000001"]
    assert report.failed == []

    queries = [
        request.url.params.get("query")
        for request in requests
        if "ebi.ac.uk" in str(request.url)
    ]
    assert queries == ["EXT_ID:22222222 AND SRC:MED"]

    trials = list(csv.DictReader((tmp_path / "gold_trials.csv").open(encoding="utf-8")))
    assert len(trials) == 1
    # make_template never decides the split.
    assert trials[0]["split"] == ""
    assert trials[0]["open_access"] == "1"
    assert trials[0]["pmid"] == "22222222"
    outcomes = list(csv.DictReader((tmp_path / "gold_outcomes.csv").open(encoding="utf-8")))
    assert [row["registered_id"] for row in outcomes] == ["P1", "P2", "S1"]
    assert outcomes[0]["notes"] == "Death from any cause"
    assert all(row["gold_category"] == "" for row in outcomes)


def test_prefill_writes_no_partial_rows_when_europepmc_fails(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "clinicaltrials.gov" in str(request.url):
            return httpx.Response(200, json=_study())
        return httpx.Response(500, text="boom")

    report = prefill(
        ["NCT00000001"], source="compare", bench_dir=tmp_path, client=_transport_client(handler)
    )
    assert report.added == []
    assert report.failed and report.failed[0][0] == "NCT00000001"
    assert not (tmp_path / "gold_trials.csv").exists()
    assert not (tmp_path / "gold_outcomes.csv").exists()


def test_prefill_rejects_a_fuzzy_pmid_mismatch(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "clinicaltrials.gov" in str(request.url):
            return httpx.Response(200, json=_study())
        wrong = _europe()
        wrong["resultList"]["result"][0]["pmid"] = "99999999"
        return httpx.Response(200, json=wrong)

    report = prefill(
        ["NCT00000001"], source="compare", bench_dir=tmp_path, client=_transport_client(handler)
    )
    assert report.added == []
    assert report.failed
    assert not (tmp_path / "gold_trials.csv").exists()


def test_make_template_main_exits_nonzero_on_failed_fetch(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        mt, "prefill", lambda *args, **kwargs: PrefillReport(failed=[("NCT1", "boom")])
    )
    monkeypatch.setattr(mt.httpx, "Client", lambda *a, **k: contextlib.nullcontext(object()))
    assert mt.main(["NCT1", "--bench-dir", str(tmp_path)]) == 1
    assert "failed" in capsys.readouterr().err


# --- split ---------------------------------------------------------------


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


def test_split_largest_remainder_hits_global_share_and_min_one() -> None:
    ten = [_trial(f"NCT{i:08d}", f"Journal {i}") for i in range(10)]
    assign_splits(ten)
    assert sum(row["split"] == "dev" for row in ten) == 4

    five = [
        _trial(f"NCT{journal}{i:04d}", f"Journal {journal}")
        for journal in range(5)
        for i in range(4)
    ]
    assign_splits(five)
    assert sum(row["split"] == "dev" for row in five) == 8
    for journal in range(5):
        assert sum(
            row["split"] == "dev" for row in five if row["journal"] == f"Journal {journal}"
        ) >= 1


def test_split_normalises_journal_names() -> None:
    rows = [
        _trial("NCT1", "The Lancet"),
        _trial("NCT2", "the lancet."),
        _trial("NCT3", "THE LANCET"),
    ]
    assign_splits(rows)
    # One normalised stratum of 3 -> round(0.4 * 3) = 1 dev trial.
    assert sum(row["split"] == "dev" for row in rows) == 1


def test_split_hash_is_row_order_invariant_across_csv_roundtrip(tmp_path: Path) -> None:
    rows = [_trial("NCT2", "A"), _trial("NCT1", "A"), _trial("NCT3", "B")]
    assign_splits(rows)
    digest = split_hash(rows)

    path = tmp_path / "gold_trials.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRIALS_HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    reread = list(csv.DictReader(path.open(encoding="utf-8")))
    assert split_hash(reread) == digest
    assert split_hash(list(reversed(rows))) == digest
    assert digest == hashlib.sha256(
        "".join(f"{row['nct_id']},{row['split']}\n" for row in sorted(rows, key=lambda r: r["nct_id"])).encode()
    ).hexdigest()


def test_split_refuses_to_overwrite_fingerprint_without_force(tmp_path: Path) -> None:
    rows = [_trial(f"NCT{i}", "J") for i in range(4)]
    with (tmp_path / "gold_trials.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRIALS_HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    sha = tmp_path / "split.sha256"
    sha.write_text("old\n", encoding="utf-8")

    from bench import split as split_module

    assert split_module.main(["--bench-dir", str(tmp_path)]) == 2
    assert sha.read_text(encoding="utf-8") == "old\n"
    assert split_module.main(["--bench-dir", str(tmp_path), "--force"]) == 0
    assert sha.read_text(encoding="utf-8").strip() != "old"


# --- runner helpers ------------------------------------------------------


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


def _result(
    nct_id: str,
    decisions: list[Decision],
    *,
    discrepant: bool,
    drift: bool = False,
    source: str = "oa_xml",
    usage: Usage | None = None,
) -> AuditResult:
    flags = (DriftFlag.REGISTRY_UPDATED_AFTER_PUBLICATION,) if drift else ()
    return AuditResult(
        ids=ResolvedIds(nct_id=nct_id),
        registry=RegistryRecord(nct_id=nct_id, title="t", outcomes=(), drift_flags=flags),
        paper_source=source,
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
        usage=usage or Usage(input_tokens=100, output_tokens=50, usd=0.002),
    )


def _write_gold(
    bench_dir: Path,
    trials: list[dict[str, str]],
    outcomes: list[dict[str, str]],
    *,
    write_hash: bool = False,
) -> None:
    bench_dir.mkdir(parents=True, exist_ok=True)
    with (bench_dir / "gold_trials.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRIALS_HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(trials)
    with (bench_dir / "gold_outcomes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTCOMES_HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(outcomes)
    if write_hash:
        (bench_dir / "split.sha256").write_text(split_hash(trials) + "\n", encoding="utf-8")


# --- runner core ---------------------------------------------------------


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
    calls: list[str] = []

    def fake_audit(nct, *, client, llm, embedder, pdf=None):
        calls.append(nct)
        return results[nct]

    out = tmp_path / "out.json"
    config = runner.Config(split="dev", runs=2, out=out, bench_dir=tmp_path)
    result = runner.run(
        config, audit_fn=fake_audit, client=object(), llm=object(), embedder=object()
    )

    assert len(calls) == 4
    assert result["n_trials"] == 2
    assert result["n_outcome_decisions"] == 4
    metrics = result["metrics"]
    assert metrics["outcome"]["macro_f1"] == pytest.approx(1.0)
    assert metrics["count_mae"] == 0.0
    assert metrics["trial"]["balanced_accuracy"] == 1.0
    assert metrics["trial"]["mcc"] == pytest.approx(1.0)
    assert metrics["stability"] == 1.0
    assert metrics["trial_stability"] == 1.0
    assert metrics["alignment_rate"] == 1.0
    assert metrics["n_quotes"] == 2
    assert metrics["cost"]["mean_usd"] == pytest.approx(0.002)
    assert "raw_accuracy" not in metrics["trial"]
    assert "raw_accuracy" not in json.dumps(result)
    assert len(result["per_trial"]) == 2

    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["n_trials"] == 2
    assert saved["config"]["split"] == "dev"
    assert saved["config"]["force_holdout"] is False


def test_new_decisions_without_index_are_counted_per_decision(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", new_primary="3")],
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
    )
    decisions = [
        _decision("MATCHED_EXACT", "P1"),
        _decision("NEW_PRIMARY", reported_index=None, major=True),
        _decision("NEW_PRIMARY", reported_index=None, major=True),
        _decision("NEW_PRIMARY", reported_index=None, major=True),
    ]
    result = runner.run(
        runner.Config(split="dev", out=tmp_path / "out.json", bench_dir=tmp_path),
        audit_fn=lambda nct, *, client, llm, embedder, pdf=None: _result(
            nct, decisions, discrepant=True
        ),
        client=None,
        llm=None,
        embedder=None,
    )
    assert result["per_trial"][0]["pred_counts"]["NEW_PRIMARY"] == 3
    assert result["metrics"]["count_mae"] == 0.0


def test_absorbed_indices_are_not_new_outcomes() -> None:
    decision = SimpleNamespace(
        category=Category.MATCHED_EXACT,
        registered_id="P1",
        reported_index=0,
        absorbed=(0, 1),
    )
    new = SimpleNamespace(
        category=Category.NEW_PRIMARY,
        registered_id=None,
        reported_index=0,
        absorbed=(),
    )
    extra = SimpleNamespace(
        category=Category.NEW_PRIMARY,
        registered_id=None,
        reported_index=5,
        absorbed=(),
    )
    counts = runner._predicted_counts([decision, new, extra], {"P1": "MATCHED_EXACT"})
    # index 0 is an absorbed extra timepoint; index 5 is genuinely new.
    assert counts["NEW_PRIMARY"] == 1


def test_stability_covers_new_counts_and_trial_verdicts(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1")],
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
    )
    state = {"n": 0}

    def fake(nct, *, client, llm, embedder, pdf=None):
        state["n"] += 1
        if state["n"] == 1:
            return _result(nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False)
        return _result(
            nct,
            [_decision("MATCHED_EXACT", "P1"), _decision("NEW_PRIMARY", major=True)],
            discrepant=True,
        )

    result = runner.run(
        runner.Config(split="dev", runs=2, out=tmp_path / "out.json", bench_dir=tmp_path),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    assert result["metrics"]["stability"] == pytest.approx(2 / 3)
    assert result["metrics"]["trial_stability"] == 0.0


# --- holdout discipline --------------------------------------------------


def test_holdout_lock_is_fixed_path_records_state_and_guards_reruns(tmp_path: Path) -> None:
    trials = [_trial_row("NCT1", split="holdout")]
    _write_gold(
        tmp_path,
        trials,
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
        write_hash=True,
    )
    fake = lambda nct, *, client, llm, embedder, pdf=None: _result(  # noqa: E731
        nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False
    )
    config = runner.Config(split="holdout", out=tmp_path / "peek.json", bench_dir=tmp_path)
    result = runner.run(
        config, audit_fn=fake, client=None, llm=None, embedder=None, argv=["--split", "holdout"]
    )
    assert result["n_trials"] == 1
    assert result["config"]["force_holdout"] is False

    lock_path = tmp_path / "results" / "HOLDOUT_LOCK"
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    assert payload["split_hash"] == split_hash(trials)
    assert payload["argv"] == ["--split", "holdout"]
    assert payload["force_holdout"] is False
    assert payload["utc_time"]
    assert payload["git_sha"] is None or len(payload["git_sha"]) == 40

    with pytest.raises(runner.HoldoutLocked):
        runner.run(
            runner.Config(split="holdout", out=tmp_path / "again.json", bench_dir=tmp_path),
            audit_fn=fake,
            client=None,
            llm=None,
            embedder=None,
        )
    assert not (tmp_path / "again.json").exists()


def test_split_all_including_holdout_is_guarded(tmp_path: Path) -> None:
    trials = [_trial_row("NCT1", split="dev"), _trial_row("NCT2", split="holdout")]
    _write_gold(
        tmp_path,
        trials,
        [
            _outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT"),
            _outcome_row("NCT2", "P1", "primary", "MATCHED_EXACT"),
        ],
        write_hash=True,
    )
    fake = lambda nct, *, client, llm, embedder, pdf=None: _result(  # noqa: E731
        nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False
    )
    first = runner.run(
        runner.Config(split="all", out=tmp_path / "all.json", bench_dir=tmp_path),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    assert first["n_trials"] == 2
    assert (tmp_path / "results" / "HOLDOUT_LOCK").exists()

    with pytest.raises(runner.HoldoutLocked):
        runner.run(
            runner.Config(split="all", out=tmp_path / "all2.json", bench_dir=tmp_path),
            audit_fn=fake,
            client=None,
            llm=None,
            embedder=None,
        )


def test_custom_out_does_not_bypass_the_holdout_lock(tmp_path: Path) -> None:
    trials = [_trial_row("NCT1", split="holdout")]
    _write_gold(
        tmp_path,
        trials,
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
        write_hash=True,
    )
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "HOLDOUT_LOCK").write_text("{}", encoding="utf-8")
    fake = lambda nct, *, client, llm, embedder, pdf=None: _result(  # noqa: E731
        nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False
    )
    with pytest.raises(runner.HoldoutLocked):
        runner.run(
            runner.Config(split="holdout", out=tmp_path / "peek.json", bench_dir=tmp_path),
            audit_fn=fake,
            client=None,
            llm=None,
            embedder=None,
        )
    assert not (tmp_path / "peek.json").exists()


def test_forced_holdout_records_flag_in_lock_and_json(tmp_path: Path) -> None:
    trials = [_trial_row("NCT1", split="holdout")]
    _write_gold(
        tmp_path,
        trials,
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
        write_hash=True,
    )
    fake = lambda nct, *, client, llm, embedder, pdf=None: _result(  # noqa: E731
        nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False
    )
    result = runner.run(
        runner.Config(
            split="holdout",
            bench_dir=tmp_path,
            force_holdout=True,
            out=tmp_path / "forced.json",
        ),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    assert result["config"]["force_holdout"] is True
    lock = json.loads((tmp_path / "results" / "HOLDOUT_LOCK").read_text(encoding="utf-8"))
    assert lock["force_holdout"] is True


def test_split_hash_mismatch_refuses_any_run(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1")],
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
    )
    (tmp_path / "split.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
    with pytest.raises(runner.HoldoutLocked, match="fingerprint mismatch"):
        runner.run(
            runner.Config(split="dev", out=tmp_path / "out.json", bench_dir=tmp_path),
            audit_fn=lambda *a, **k: None,
            client=None,
            llm=None,
            embedder=None,
        )


def test_empty_holdout_refuses_without_writing_results_or_lock(tmp_path: Path) -> None:
    _write_gold(tmp_path, [], [])
    with pytest.raises(runner.EmptyBenchmarkError):
        runner.run(
            runner.Config(split="holdout", bench_dir=tmp_path),
            audit_fn=lambda *a, **k: None,
            client=None,
            llm=None,
            embedder=None,
        )
    assert not (tmp_path / "results" / "HOLDOUT_LOCK").exists()
    assert not (tmp_path / "results" / "holdout.json").exists()

    rc = runner.main(
        ["--split", "holdout", "--bench-dir", str(tmp_path)],
        audit_fn=lambda *a, **k: None,
        client=None,
        llm=None,
        embedder=None,
    )
    assert rc != 0


# --- gold validation -----------------------------------------------------


@pytest.mark.parametrize(
    ("trial", "outcome_category", "message"),
    [
        (_trial_row("NCT1"), "MISSING_PRIM", "row 2"),
        (_trial_row("NCT1"), "NEW_PRIMARY", "row 2"),
        (_trial_row("NCT1", new_primary="-1"), "MATCHED_EXACT", "row 2"),
        (_trial_row("NCT1", new_secondary="many"), "MATCHED_EXACT", "row 2"),
        (_trial_row("NCT1", discrepant="2"), "MATCHED_EXACT", "row 2"),
        (_trial_row("NCT1", discrepant=""), "MATCHED_EXACT", "row 2"),
    ],
)
def test_gold_validation_rejects_bad_rows_with_row_number(
    tmp_path: Path, trial, outcome_category, message
) -> None:
    _write_gold(
        tmp_path,
        [trial],
        [_outcome_row("NCT1", "P1", "primary", outcome_category)],
    )
    with pytest.raises(runner.GoldValidationError) as excinfo:
        runner.validate_config(runner.Config(split="dev", bench_dir=tmp_path))
    assert message in str(excinfo.value)


def test_gold_validation_rejects_trial_without_outcomes(tmp_path: Path) -> None:
    _write_gold(tmp_path, [_trial_row("NCT1")], [])
    with pytest.raises(runner.GoldValidationError, match="row 2"):
        runner.validate_config(runner.Config(split="dev", bench_dir=tmp_path))


# --- cost ----------------------------------------------------------------


class _Boom(Exception):
    def __init__(self, usage: Usage):
        super().__init__("boom")
        self.usage = usage


def test_cost_totals_every_run_and_failed_attempts(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1")],
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
    )
    state = {"n": 0}

    def fake(nct, *, client, llm, embedder, pdf=None):
        state["n"] += 1
        if state["n"] == 2:
            raise _Boom(Usage(input_tokens=10, output_tokens=5, usd=0.005))
        return _result(nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False)

    result = runner.run(
        runner.Config(split="dev", runs=2, out=tmp_path / "out.json", bench_dir=tmp_path),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    assert result["usage"]["total_usd"] == pytest.approx(0.007)
    assert result["metrics"]["mean_usd_per_paper_per_run"] == pytest.approx(0.0035)
    assert result["skipped"][0]["nct_id"] == "NCT1"


# --- abstract_only and drift --------------------------------------------


def test_abstract_only_is_excluded_and_reported_separately(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1"), _trial_row("NCT2")],
        [
            _outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT"),
            _outcome_row("NCT2", "P1", "primary", "MATCHED_EXACT"),
        ],
    )
    results = {
        "NCT1": _result(
            "NCT1", [_decision("MATCHED_EXACT", "P1")], discrepant=False, source="abstract_only"
        ),
        "NCT2": _result("NCT2", [_decision("MATCHED_EXACT", "P1")], discrepant=False),
    }
    result = runner.run(
        runner.Config(split="dev", out=tmp_path / "out.json", bench_dir=tmp_path),
        audit_fn=lambda nct, *, client, llm, embedder, pdf=None: results[nct],
        client=None,
        llm=None,
        embedder=None,
    )
    assert result["n_trials"] == 1
    assert result["n_abstract_only"] == 1
    assert result["abstract_only_excluded"][0]["nct_id"] == "NCT1"
    assert "MISSING" in result["abstract_only_excluded"][0]["note"]


def test_drift_trials_stay_in_headline_with_a_no_drift_subset(tmp_path: Path) -> None:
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
    assert result["n_trials"] == 2
    assert result["n_drift_flagged"] == 1
    assert result["metrics"]["outcome"]["n"] == 2
    assert result["metrics_no_drift"]["n_trials"] == 1
    drift_row = result["excluded_drift"][0]
    assert drift_row["nct_id"] == "NCT2"
    assert drift_row["gold_discrepant"] is False
    assert drift_row["gold_counts"]["MATCHED_EXACT"] == 1


# --- CLI preflight -------------------------------------------------------


def test_main_refuses_invalid_runs_before_loading_anything(tmp_path: Path) -> None:
    assert runner.main(["--runs", "0", "--bench-dir", str(tmp_path)]) == 2


def test_main_requires_api_key_before_loading_the_embedder(
    tmp_path: Path, monkeypatch
) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1")],
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
    )
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.delenv("TRIALGUARD_LLM_API_KEY", raising=False)

    class _ExplodingEmbedder:
        def __init__(self, *args, **kwargs):
            raise AssertionError("embedder loaded before preflight")

    monkeypatch.setitem(
        sys.modules, "trialguard.embed", types.SimpleNamespace(FastEmbedder=_ExplodingEmbedder)
    )
    rc = runner.main(["--split", "dev", "--bench-dir", str(tmp_path), "--out", str(tmp_path / "o.json")])
    assert rc == 2
    assert not (tmp_path / "o.json").exists()


def test_load_dotenv_parses_and_does_not_override(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text(
        "# comment\n\nTRIALGUARD_LLM_API_KEY=abc\n"
        'export TRIALGUARD_LLM_MODEL="m/x"\n'
        "TRIALGUARD_LLM_REASONING_EFFORT='none'\n"
        "KEEP=fromfile\n",
        encoding="utf-8",
    )
    environ = {"KEEP": "preset"}
    runner._load_dotenv(path, environ)
    assert environ["TRIALGUARD_LLM_API_KEY"] == "abc"
    assert environ["TRIALGUARD_LLM_MODEL"] == "m/x"
    assert environ["TRIALGUARD_LLM_REASONING_EFFORT"] == "none"
    assert environ["KEEP"] == "preset"


def test_main_closes_the_httpx_client_it_owns(tmp_path: Path, monkeypatch) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1")],
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
    )
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setenv("TRIALGUARD_LLM_API_KEY", "x")
    created: list = []

    class _Client:
        def __init__(self, *args, **kwargs):
            self.closed = False
            created.append(self)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(httpx, "Client", _Client)
    rc = runner.main(
        ["--split", "dev", "--bench-dir", str(tmp_path), "--out", str(tmp_path / "o.json")],
        audit_fn=lambda nct, *, client, llm, embedder, pdf=None: _result(
            nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False
        ),
        llm=object(),
        embedder=object(),
    )
    assert rc == 0
    assert created and created[0].closed


# --- output honesty ------------------------------------------------------


def test_main_prints_markdown_table_with_n_and_honesty_notes(tmp_path: Path, capsys) -> None:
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
    assert "| Outcome decisions | 1 |" in captured
    assert "No confidence intervals (N too small)." in captured
    assert "| Predicted |" in captured
    assert out.exists()


def test_markdown_warns_on_small_holdout_and_shows_drift_gold(tmp_path: Path, capsys) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", split="holdout", discrepant="1")],
        [_outcome_row("NCT1", "P1", "primary", "MISSING_PRIMARY")],
        write_hash=True,
    )
    result = runner.run(
        runner.Config(split="holdout", out=tmp_path / "out.json", bench_dir=tmp_path),
        audit_fn=lambda nct, *, client, llm, embedder, pdf=None: _result(
            nct, [_decision("NEW_PRIMARY", major=True)], discrepant=True, drift=True
        ),
        client=None,
        llm=None,
        embedder=None,
    )
    runner.print_markdown(result)
    captured = capsys.readouterr().out
    assert "Holdout N = 1" in captured
    assert "Gold discrepant" in captured
    assert "single-class gold" in captured


def test_default_results_names() -> None:
    assert runner.default_out(runner.Config(split="holdout")).name == "holdout.json"
    assert runner.default_out(runner.Config(split="dev", oa_only=True)).name == "dev-oa.json"
    assert runner.default_out(runner.Config(split="dev", baseline=True)).name == "dev-baseline.json"
