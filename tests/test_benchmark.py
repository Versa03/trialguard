import contextlib
import csv
import hashlib
import json
import os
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


def test_largest_remainder_keeps_a_holdout_in_a_two_trial_stratum() -> None:
    from bench.split import largest_remainder

    allocation = largest_remainder(
        [2, 1, 1, 1], target=2, ranks=[0, 1, 2, 3], dev_fraction=0.4
    )
    assert allocation == [1, 1, 0, 0]
    assert sum(allocation) == 2
    # A size-2 stratum must not be filled to 2 dev (which would leave 0 holdout).
    assert 2 - allocation[0] == 1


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
    source: str = "oa_fallback",
    doi: str = "",
    pmid: str = "",
    audit_nct: str = "",
) -> dict[str, str]:
    return {
        "nct_id": nct_id,
        "pmid": pmid,
        "pmcid": "",
        "doi": doi,
        "audit_nct": audit_nct,
        "journal": "J",
        "pub_date": "",
        "split": split,
        "open_access": open_access,
        "source": source,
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
        [_trial_row("NCT1", new_primary="3", discrepant="1")],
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


def test_reported_non_endpoint_is_not_a_novel_outcome() -> None:
    decision = SimpleNamespace(
        category=Category.REPORTED_NON_ENDPOINT,
        registered_id=None,
        reported_index=3,
        absorbed=(),
    )
    counts = runner._predicted_counts([decision], {"P1": "MATCHED_EXACT"})
    assert counts["NEW_PRIMARY"] == 0
    assert counts["NEW_SECONDARY"] == 0
    keys = runner._outcome_keys("NCT1", [decision])
    assert not any(key.startswith("NCT1:cat:") for key in keys)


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
    # One registered outcome key + one novel-outcome key; only the registered outcome
    # is stable across runs, so 1/2 (the registered outcome used to be counted twice).
    assert result["metrics"]["stability"] == pytest.approx(0.5)
    assert result["metrics"]["trial_stability"] == 0.0


def test_outcome_verdict_swap_is_zero_stability(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", discrepant="1")],
        [
            _outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT"),
            _outcome_row("NCT1", "P2", "primary", "MISSING_PRIMARY"),
        ],
    )
    state = {"n": 0}

    def fake(nct, *, client, llm, embedder, pdf=None):
        state["n"] += 1
        if state["n"] % 2:
            decisions = [
                _decision("MATCHED_EXACT", "P1"),
                _decision("MISSING_PRIMARY", "P2"),
            ]
        else:
            decisions = [
                _decision("MISSING_PRIMARY", "P1"),
                _decision("MATCHED_EXACT", "P2"),
            ]
        return _result(nct, decisions, discrepant=True)

    result = runner.run(
        runner.Config(split="dev", runs=2, out=tmp_path / "out.json", bench_dir=tmp_path),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    # Every registered outcome flipped: 100% flip must report 0.0, not 0.5.
    assert result["metrics"]["stability"] == 0.0


def test_absorbed_new_decision_never_produces_a_stability_key() -> None:
    matched = SimpleNamespace(
        category=Category.MATCHED_EXACT,
        registered_id="P1",
        reported_index=0,
        absorbed=(0, 1),
    )
    absorbed_new = SimpleNamespace(
        category=Category.NEW_PRIMARY,
        registered_id=None,
        reported_index=0,
        absorbed=(),
    )
    genuine_new = SimpleNamespace(
        category=Category.NEW_PRIMARY,
        registered_id=None,
        reported_index=5,
        absorbed=(),
    )
    keys = runner._outcome_keys("NCT1", [matched, absorbed_new, genuine_new])
    assert set(keys) == {"NCT1:reg:P1", "NCT1:cat:NEW_PRIMARY#0"}
    assert keys["NCT1:reg:P1"] == "MATCHED_EXACT"
    assert keys["NCT1:cat:NEW_PRIMARY#0"] == "NEW_PRIMARY"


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
    ledger = json.loads(lock_path.read_text(encoding="utf-8"))
    assert set(ledger) == {"trialguard", "baseline"}
    assert ledger["baseline"] == []
    payload = ledger["trialguard"][0]
    assert payload["mode"] == "trialguard"
    assert payload["split_hash"] == split_hash(trials)
    assert payload["argv"] == ["--split", "holdout"]
    assert payload["force_holdout"] is False
    assert payload["utc_time"]
    assert payload["git_sha"] is None or len(payload["git_sha"]) == 40
    # A content hash over both CSVs is recorded in the lock and the results JSON.
    assert payload["gold_sha256"] == runner.gold_content_hash(tmp_path)
    assert result["gold_sha256"] == payload["gold_sha256"]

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
    ledger = json.loads((tmp_path / "results" / "HOLDOUT_LOCK").read_text(encoding="utf-8"))
    assert ledger["trialguard"][0]["force_holdout"] is True


def test_baseline_and_trialguard_holdout_use_their_own_slots(tmp_path: Path) -> None:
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
    first = runner.run(
        runner.Config(split="holdout", out=tmp_path / "tg.json", bench_dir=tmp_path),
        audit_fn=fake, client=None, llm=None, embedder=None,
    )
    assert first["n_trials"] == 1
    # The LLM-only baseline is part of the same single holdout evaluation, in its own slot.
    base = runner.run(
        runner.Config(
            split="holdout", baseline=True, out=tmp_path / "base.json", bench_dir=tmp_path
        ),
        audit_fn=fake, client=None, llm=None, embedder=None,
    )
    assert base["n_trials"] == 1
    assert base["config"]["baseline"] is True

    ledger = json.loads((tmp_path / "results" / "HOLDOUT_LOCK").read_text(encoding="utf-8"))
    assert len(ledger["trialguard"]) == 1
    assert len(ledger["baseline"]) == 1
    assert ledger["baseline"][0]["mode"] == "baseline"

    with pytest.raises(runner.HoldoutLocked):
        runner.run(
            runner.Config(split="holdout", out=tmp_path / "tg2.json", bench_dir=tmp_path),
            audit_fn=fake, client=None, llm=None, embedder=None,
        )
    with pytest.raises(runner.HoldoutLocked):
        runner.run(
            runner.Config(
                split="holdout", baseline=True, out=tmp_path / "base2.json", bench_dir=tmp_path
            ),
            audit_fn=fake, client=None, llm=None, embedder=None,
        )

    # A forced rerun is allowed and appended, not overwritten.
    forced = runner.run(
        runner.Config(
            split="holdout",
            baseline=True,
            force_holdout=True,
            out=tmp_path / "base3.json",
            bench_dir=tmp_path,
        ),
        audit_fn=fake, client=None, llm=None, embedder=None,
    )
    assert forced["config"]["force_holdout"] is True
    ledger = json.loads((tmp_path / "results" / "HOLDOUT_LOCK").read_text(encoding="utf-8"))
    assert len(ledger["baseline"]) == 2
    assert ledger["baseline"][1]["force_holdout"] is True


def test_zero_audits_do_not_burn_the_holdout_lock(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", split="holdout", open_access="0")],
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
        write_hash=True,
    )
    calls: list[str] = []

    def fake(nct, *, client, llm, embedder, pdf=None):
        calls.append(nct)
        return _result(nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False)

    with pytest.raises(runner.EmptyBenchmarkError):
        runner.run(
            runner.Config(split="holdout", out=tmp_path / "out.json", bench_dir=tmp_path),
            audit_fn=fake, client=None, llm=None, embedder=None,
        )
    assert calls == []
    assert not (tmp_path / "results" / "HOLDOUT_LOCK").exists()
    assert not (tmp_path / "out.json").exists()


def test_crash_after_first_audit_leaves_the_lock(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", split="holdout"), _trial_row("NCT2", split="holdout")],
        [
            _outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT"),
            _outcome_row("NCT2", "P1", "primary", "MATCHED_EXACT"),
        ],
        write_hash=True,
    )
    state = {"n": 0}

    def fake(nct, *, client, llm, embedder, pdf=None):
        state["n"] += 1
        if state["n"] == 1:
            return _result(nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        runner.run(
            runner.Config(split="holdout", out=tmp_path / "out.json", bench_dir=tmp_path),
            audit_fn=fake, client=None, llm=None, embedder=None,
        )
    assert (tmp_path / "results" / "HOLDOUT_LOCK").exists()
    assert not (tmp_path / "out.json").exists()


def test_gold_sha256_detects_label_edits(tmp_path: Path) -> None:
    trials = [_trial_row("NCT1", split="holdout")]
    _write_gold(
        tmp_path, trials, [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")]
    )
    before = runner.gold_content_hash(tmp_path)
    _write_gold(
        tmp_path, trials, [_outcome_row("NCT1", "P1", "primary", "MISSING_PRIMARY")]
    )
    assert runner.gold_content_hash(tmp_path) != before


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


def test_gold_validation_rejects_duplicate_trial_rows(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1"), _trial_row("NCT1")],
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
    )
    with pytest.raises(runner.GoldValidationError, match="duplicate nct_id") as excinfo:
        runner.validate_config(runner.Config(split="dev", bench_dir=tmp_path))
    assert "row 3" in str(excinfo.value)


def test_gold_validation_rejects_duplicate_outcome_rows(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1")],
        [
            _outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT"),
            _outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT"),
        ],
    )
    with pytest.raises(runner.GoldValidationError, match="duplicate") as excinfo:
        runner.validate_config(runner.Config(split="dev", bench_dir=tmp_path))
    assert "row 3" in str(excinfo.value)


def test_gold_validation_rejects_blank_registered_id(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1")],
        [_outcome_row("NCT1", "", "primary", "MATCHED_EXACT")],
    )
    with pytest.raises(runner.GoldValidationError, match="blank") as excinfo:
        runner.validate_config(runner.Config(split="dev", bench_dir=tmp_path))
    assert "row 2" in str(excinfo.value)


@pytest.mark.parametrize(
    ("role", "category", "message"),
    [
        ("secondary", "MISSING_PRIMARY", "only valid on a primary row"),
        ("primary", "SECONDARY_PROMOTED", "only valid on a secondary row"),
        ("primary", "MISSING_SECONDARY", "only valid on a secondary row"),
        ("secondary", "PRIMARY_DEMOTED", "only valid on a primary row"),
    ],
)
def test_gold_validation_rejects_role_category_mismatch(
    tmp_path: Path, role, category, message
) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1")],
        [_outcome_row("NCT1", "X1", role, category)],
    )
    with pytest.raises(runner.GoldValidationError, match=message):
        runner.validate_config(runner.Config(split="dev", bench_dir=tmp_path))


def test_gold_validation_enforces_the_major_set_rule(tmp_path: Path) -> None:
    # Claims discrepant, but nothing in the major set applies.
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", discrepant="1")],
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
    )
    with pytest.raises(runner.GoldValidationError, match="major-set"):
        runner.validate_config(runner.Config(split="dev", bench_dir=tmp_path))

    # A primary METRIC_CHANGED is major, so discrepant=0 contradicts it.
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", discrepant="0")],
        [_outcome_row("NCT1", "P1", "primary", "METRIC_CHANGED")],
    )
    with pytest.raises(runner.GoldValidationError, match="major-set"):
        runner.validate_config(runner.Config(split="dev", bench_dir=tmp_path))

    # A secondary-only change is not major and leaves discrepant=0 valid.
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", discrepant="0")],
        [_outcome_row("NCT1", "S1", "secondary", "TIMEPOINT_CHANGED")],
    )
    runner.validate_config(runner.Config(split="dev", bench_dir=tmp_path))


# --- cost ----------------------------------------------------------------


class _Boom(Exception):
    def __init__(self, usage: Usage):
        super().__init__("boom")
        self.usage = usage


def test_cost_totals_every_run_and_failed_attempts(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1"), _trial_row("NCT2")],
        [
            _outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT"),
            _outcome_row("NCT2", "P1", "primary", "MATCHED_EXACT"),
        ],
    )
    state = {"nct1": 0}

    def fake(nct, *, client, llm, embedder, pdf=None):
        if nct == "NCT1":
            state["nct1"] += 1
            if state["nct1"] == 2:
                raise _Boom(Usage(input_tokens=10, output_tokens=5, usd=0.005))
        return _result(nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False)

    result = runner.run(
        runner.Config(split="dev", runs=2, out=tmp_path / "out.json", bench_dir=tmp_path),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    # NCT1 failed a repeat: skipped and out of per_trial, but all spend counts.
    assert [row["nct_id"] for row in result["per_trial"]] == ["NCT2"]
    assert result["skipped"][0]["nct_id"] == "NCT1"
    assert result["usage"]["total_usd"] == pytest.approx(0.011)
    assert result["metrics"]["total_usd"] == pytest.approx(0.011)
    # 4 billed attempts ($0.002, $0.005, $0.002, $0.002), not n_trials * runs = 2.
    assert result["metrics"]["mean_usd_per_paper_per_run"] == pytest.approx(0.011 / 4)


def test_partial_failure_on_any_repeat_is_excluded_consistently(tmp_path: Path) -> None:
    # Neon's runs=5 repro: NCT1 succeeds run 1 ($0.05) then aborts on run 2.
    _write_gold(
        tmp_path,
        [_trial_row("NCT1"), _trial_row("NCT2")],
        [
            _outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT"),
            _outcome_row("NCT2", "P1", "primary", "MATCHED_EXACT"),
        ],
    )
    state = {"nct1": 0}

    def fake(nct, *, client, llm, embedder, pdf=None):
        if nct == "NCT1":
            state["nct1"] += 1
            if state["nct1"] == 2:
                raise RuntimeError("transient 502")
            return _result(
                nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False,
                usage=Usage(input_tokens=1, output_tokens=1, usd=0.05),
            )
        return _result(
            nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False,
            usage=Usage(input_tokens=1, output_tokens=1, usd=0.01),
        )

    result = runner.run(
        runner.Config(split="dev", runs=5, out=tmp_path / "out.json", bench_dir=tmp_path),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    assert [row["nct_id"] for row in result["per_trial"]] == ["NCT2"]
    assert [row["nct_id"] for row in result["skipped"]] == ["NCT1"]
    assert "run 2" in result["skipped"][0]["reason"]
    # n_trials counts only complete trials; NCT1 never enters the metrics.
    assert result["n_trials"] == 1
    assert result["metrics"]["outcome"]["n"] == 1
    assert result["metrics"]["stability"] == 1.0
    assert result["metrics"]["trial_stability"] == 1.0
    # Spend includes NCT1's aborted run: 0.05 + 5 * 0.01 = $0.10 over 6 billed runs.
    assert result["usage"]["total_usd"] == pytest.approx(0.10)
    assert result["metrics"]["mean_usd_per_paper_per_run"] == pytest.approx(0.10 / 6)


def test_results_write_is_atomic(tmp_path: Path, monkeypatch) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1")],
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
    )
    out = tmp_path / "out.json"
    out.write_text("SENTINEL", encoding="utf-8")

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        runner.run(
            runner.Config(split="dev", out=out, bench_dir=tmp_path),
            audit_fn=lambda nct, *, client, llm, embedder, pdf=None: _result(
                nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False
            ),
            client=None,
            llm=None,
            embedder=None,
        )
    # The existing result file is never truncated by a failed write.
    assert out.read_text(encoding="utf-8") == "SENTINEL"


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


def test_main_refuses_a_locked_holdout_before_loading_the_embedder(
    tmp_path: Path, monkeypatch
) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", split="holdout")],
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
        write_hash=True,
    )
    results = tmp_path / "results"
    results.mkdir()
    (results / "HOLDOUT_LOCK").write_text(
        json.dumps({"trialguard": [{"mode": "trialguard"}], "baseline": []}),
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setenv("TRIALGUARD_LLM_API_KEY", "x")

    class _ExplodingEmbedder:
        def __init__(self, *args, **kwargs):
            raise AssertionError("embedder loaded before the holdout preflight")

    monkeypatch.setitem(
        sys.modules, "trialguard.embed", types.SimpleNamespace(FastEmbedder=_ExplodingEmbedder)
    )
    out = tmp_path / "o.json"
    assert runner.main(["--split", "holdout", "--bench-dir", str(tmp_path), "--out", str(out)]) == 2
    assert not out.exists()


def test_legacy_results_error_names_the_file_that_exists(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", split="holdout")],
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
        write_hash=True,
    )
    results = tmp_path / "results"
    results.mkdir()
    (results / "holdout.json").write_text("{}", encoding="utf-8")
    with pytest.raises(runner.HoldoutLocked) as excinfo:
        runner.run(
            runner.Config(split="holdout", out=tmp_path / "o.json", bench_dir=tmp_path),
            audit_fn=lambda *a, **k: None,
            client=None,
            llm=None,
            embedder=None,
        )
    message = str(excinfo.value)
    assert "holdout.json" in message
    assert "HOLDOUT_LOCK" not in message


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


# --- COMPare coarse scoring ---------------------------------------------


def test_validator_accepts_the_reported_category(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", source="compare")],
        [_outcome_row("NCT1", "P1", "primary", "REPORTED")],
    )
    runner.validate_config(runner.Config(split="dev", bench_dir=tmp_path))


def test_coarse_collapse_makes_every_reported_verdict_count(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [
            _trial_row("NCT1", source="compare"),
            _trial_row("NCT2", source="compare", new_secondary="2"),
        ],
        [
            _outcome_row("NCT1", "P1", "primary", "REPORTED"),
            _outcome_row("NCT1", "S1", "secondary", "MISSING_SECONDARY"),
            _outcome_row("NCT2", "P1", "primary", "REPORTED"),
        ],
    )
    results = {
        "NCT1": _result(
            "NCT1",
            [
                _decision("TIMEPOINT_CHANGED", "P1"),
                _decision("MISSING_SECONDARY", "S1"),
            ],
            discrepant=False,
        ),
        "NCT2": _result(
            "NCT2",
            [
                _decision("PRIMARY_DEMOTED", "P1"),
                _decision("NEW_PRIMARY", reported_index=0, major=True),
                _decision("NEW_SECONDARY", reported_index=1),
            ],
            discrepant=True,
        ),
    }
    result = runner.run(
        runner.Config(split="dev", out=tmp_path / "out.json", bench_dir=tmp_path),
        audit_fn=lambda nct, *, client, llm, embedder, pdf=None: results[nct],
        client=None,
        llm=None,
        embedder=None,
    )
    metrics_json = result["metrics"]
    assert metrics_json["outcome"]["macro_f1"] == pytest.approx(1.0)
    assert set(metrics_json["outcome"]["per_category"]) == {"REPORTED", "MISSING_SECONDARY"}
    # Novel-count MAE: gold_new_secondary 2 vs predicted NEW_PRIMARY + NEW_SECONDARY = 2.
    assert metrics_json["count_mae"] == 0.0
    assert metrics_json["coarse_only"] is True
    # COMPare trial-level verdict is "any MISSING_PRIMARY predicted".
    assert result["per_trial"][1]["pred_discrepant"] is False


def test_a_reported_prediction_on_a_missing_gold_row_is_a_false_positive(
    tmp_path: Path,
) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", source="compare", discrepant="1")],
        [_outcome_row("NCT1", "P1", "primary", "MISSING_PRIMARY")],
    )
    result = runner.run(
        runner.Config(split="dev", out=tmp_path / "out.json", bench_dir=tmp_path),
        audit_fn=lambda nct, *, client, llm, embedder, pdf=None: _result(
            nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False
        ),
        client=None,
        llm=None,
        embedder=None,
    )
    score = result["metrics"]["outcome"]["per_category"]["REPORTED"]
    assert score["support"] == 0
    assert score["predicted"] == 1


def test_doi_is_used_as_the_audit_identifier_and_a_mismatch_is_skipped(
    tmp_path: Path,
) -> None:
    _write_gold(
        tmp_path,
        [
            _trial_row("NCT1", source="compare", doi="10.1000/a"),
            _trial_row("NCT2", source="compare", doi="10.1000/b"),
        ],
        [
            _outcome_row("NCT1", "P1", "primary", "REPORTED"),
            _outcome_row("NCT2", "P1", "primary", "REPORTED"),
        ],
    )
    calls: list[str] = []

    def fake(identifier, *, client, llm, embedder, pdf=None):
        calls.append(identifier)
        if identifier == "10.1000/a":
            return _result("NCT9", [_decision("MATCHED_EXACT", "P1")], discrepant=False)
        return _result("NCT2", [_decision("MATCHED_EXACT", "P1")], discrepant=False)

    result = runner.run(
        runner.Config(split="dev", out=tmp_path / "out.json", bench_dir=tmp_path),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    assert calls == ["10.1000/a", "10.1000/b"]
    assert [row["nct_id"] for row in result["per_trial"]] == ["NCT2"]
    assert "resolved to NCT9" in result["skipped"][0]["reason"]


def test_audit_nct_audits_a_shared_publication_by_its_own_registration(
    tmp_path: Path,
) -> None:
    # COMPare 19A/19B share one DOI; resolving the DOI always lands on the sibling
    # registration. audit_nct pins the audit to the trial's own registry id.
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", source="compare", doi="10.1000/shared", audit_nct="NCT1")],
        [_outcome_row("NCT1", "P1", "primary", "REPORTED")],
    )
    calls: list[str] = []

    def fake(identifier, *, client, llm, embedder, pdf=None):
        calls.append(identifier)
        return _result("NCT1", [_decision("MATCHED_EXACT", "P1")], discrepant=False)

    result = runner.run(
        runner.Config(split="dev", out=tmp_path / "out.json", bench_dir=tmp_path),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    assert calls == ["NCT1"]
    assert [row["nct_id"] for row in result["per_trial"]] == ["NCT1"]
    assert result["skipped"] == []


def test_pred_discrepant_only_counts_primaries_with_a_gold_row(
    tmp_path: Path,
) -> None:
    # P2 is registered but has no gold row. A predicted MISSING_PRIMARY on it must
    # not create a false-positive trial verdict.
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", source="compare", discrepant="0")],
        [_outcome_row("NCT1", "P1", "primary", "REPORTED")],
    )
    result = runner.run(
        runner.Config(split="dev", out=tmp_path / "out.json", bench_dir=tmp_path),
        audit_fn=lambda nct, *, client, llm, embedder, pdf=None: _result(
            nct,
            [
                _decision("MATCHED_EXACT", "P1"),
                _decision("MISSING_PRIMARY", "P2", major=True),
            ],
            discrepant=False,
        ),
        client=None,
        llm=None,
        embedder=None,
    )
    assert result["per_trial"][0]["pred_discrepant"] is False


def test_trial_stability_uses_the_coarse_prediction_for_compare_trials(
    tmp_path: Path,
) -> None:
    # The fine result.discrepant flips between runs, but the coarse prediction is
    # stable (the only MISSING_PRIMARY is on a registered id without a gold row),
    # so trial_stability must be 1.0.
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", source="compare", discrepant="0")],
        [_outcome_row("NCT1", "P1", "primary", "REPORTED")],
    )
    calls = {"n": 0}

    def fake(nct, *, client, llm, embedder, pdf=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return _result(
                nct,
                [
                    _decision("MATCHED_EXACT", "P1"),
                    _decision("MISSING_PRIMARY", "P2", major=True),
                ],
                discrepant=True,
            )
        return _result(
            nct,
            [_decision("MATCHED_EXACT", "P1"), _decision("MATCHED_EXACT", "P2")],
            discrepant=False,
        )

    result = runner.run(
        runner.Config(
            split="dev", out=tmp_path / "out.json", bench_dir=tmp_path, runs=2
        ),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    assert result["metrics"]["trial_stability"] == 1.0


# --- full-text selection -------------------------------------------------


def _papers_dir(tmp_path: Path, ncts: list[str]) -> Path:
    papers = tmp_path / "papers"
    papers.mkdir(exist_ok=True)
    for nct in ncts:
        (papers / f"{nct}.pdf").write_bytes(b"%PDF-1.4 test")
    return papers


def test_full_text_keeps_oa_and_pdf_trials_and_reports_sources(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [
            _trial_row("NCT1", open_access="1"),
            _trial_row("NCT2", open_access="0"),
            _trial_row("NCT3", open_access="0"),
        ],
        [
            _outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT"),
            _outcome_row("NCT2", "P1", "primary", "MATCHED_EXACT"),
            _outcome_row("NCT3", "P1", "primary", "MATCHED_EXACT"),
        ],
    )
    papers = _papers_dir(tmp_path, ["NCT2"])
    config = runner.Config(
        split="dev", full_text=True, papers_dir=papers, bench_dir=tmp_path
    )
    selected = runner._select_trials(config, runner._read_csv(
        tmp_path / "gold_trials.csv", runner.TRIALS_COLUMNS
    ))
    assert [trial["nct_id"] for trial in selected] == ["NCT1", "NCT2"]

    seen: dict[str, bytes | None] = {}

    def fake(nct, *, client, llm, embedder, pdf=None):
        seen[nct] = pdf
        return _result(
            nct,
            [_decision("MATCHED_EXACT", "P1")],
            discrepant=False,
            source="pdf" if nct == "NCT2" else "oa_xml",
        )

    result = runner.run(
        runner.Config(
            split="dev",
            full_text=True,
            papers_dir=papers,
            bench_dir=tmp_path,
            out=tmp_path / "out.json",
        ),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    assert seen == {"NCT1": None, "NCT2": b"%PDF-1.4 test"}
    assert result["n_trials"] == 2
    assert result["config"]["full_text"] is True
    assert result["paper_sources"]["scored"] == {"oa_xml": 1, "pdf": 1}
    assert result["paper_sources"]["n_no_full_text"] == 1
    assert result["paper_sources"]["no_full_text"] == ["NCT3"]
    assert runner.default_out(runner.Config(split="dev", full_text=True)).name == (
        "dev-fulltext.json"
    )


def test_oa_only_selection_ignores_local_pdfs(tmp_path: Path) -> None:
    trials = [
        _trial_row("NCT1", open_access="1"),
        _trial_row("NCT2", open_access="0"),
    ]
    _write_gold(
        tmp_path,
        trials,
        [
            _outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT"),
            _outcome_row("NCT2", "P1", "primary", "MATCHED_EXACT"),
        ],
    )
    papers = _papers_dir(tmp_path, ["NCT2"])
    selected = runner._select_trials(
        runner.Config(split="dev", oa_only=True, papers_dir=papers), trials
    )
    assert [trial["nct_id"] for trial in selected] == ["NCT1"]


def test_open_access_text_wins_over_a_local_pdf(tmp_path: Path) -> None:
    # NCT01673867-shaped: open access *and* a local PDF (a supplement). The OA text
    # must be audited and the PDF never passed; a non-OA trial still uses its PDF.
    _write_gold(
        tmp_path,
        [
            _trial_row("NCT1", open_access="1", source="compare"),
            _trial_row("NCT2", open_access="0", source="compare"),
        ],
        [
            _outcome_row("NCT1", "P1", "primary", "REPORTED"),
            _outcome_row("NCT2", "P1", "primary", "REPORTED"),
        ],
    )
    papers = _papers_dir(tmp_path, ["NCT1", "NCT2"])
    config = runner.Config(
        split="dev", full_text=True, papers_dir=papers, bench_dir=tmp_path
    )
    trials = runner._read_csv(tmp_path / "gold_trials.csv", runner.TRIALS_COLUMNS)
    assert [trial["nct_id"] for trial in runner._select_trials(config, trials)] == [
        "NCT1",
        "NCT2",
    ]
    # The plan line and the run share one rule: NCT1 is "oa", NCT2 is "pdf".
    line = runner.plan_line(config, trials)
    assert "trials=2" in line
    assert "oa=1" in line
    assert "pdf=1" in line

    seen: dict[str, bytes | None] = {}

    def fake(nct, *, client, llm, embedder, pdf=None):
        seen[nct] = pdf
        return _result(
            nct,
            [_decision("MATCHED_EXACT", "P1")],
            discrepant=False,
            source="oa_xml" if nct == "NCT1" else "pdf",
        )

    result = runner.run(
        runner.Config(
            split="dev",
            full_text=True,
            papers_dir=papers,
            bench_dir=tmp_path,
            out=tmp_path / "out.json",
        ),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    assert seen == {"NCT1": None, "NCT2": b"%PDF-1.4 test"}
    assert result["paper_sources"]["scored"] == {"oa_xml": 1, "pdf": 1}
    assert result["n_trials"] == 2


# --- budget cap ----------------------------------------------------------


def test_max_usd_stops_launching_new_audits(tmp_path: Path, capsys) -> None:
    trials = [_trial_row(f"NCT{i}") for i in range(1, 4)]
    _write_gold(
        tmp_path,
        trials,
        [_outcome_row(f"NCT{i}", "P1", "primary", "MATCHED_EXACT") for i in range(1, 4)],
    )
    calls: list[str] = []

    def fake(nct, *, client, llm, embedder, pdf=None):
        calls.append(nct)
        return _result(
            nct,
            [_decision("MATCHED_EXACT", "P1")],
            discrepant=False,
            usage=Usage(input_tokens=10, output_tokens=5, usd=0.01),
        )

    result = runner.run(
        runner.Config(
            split="dev",
            runs=1,
            max_usd=0.015,
            out=tmp_path / "out.json",
            bench_dir=tmp_path,
        ),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    assert calls == ["NCT1", "NCT2"]
    assert result["n_trials"] == 2
    budget = result["budget"]
    assert budget["stopped"] is True
    assert budget["stopped_at_nct"] == "NCT3"
    assert budget["spent_usd"] == pytest.approx(0.02)
    assert budget["n_trials_run"] == 2
    assert budget["n_trials_not_run"] == 1

    runner.print_markdown(result)
    # The report says the cap stopped the run.
    assert "Stopped launching new audits" in capsys.readouterr().out


def test_max_usd_not_reached_does_not_stop(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1")],
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
    )
    result = runner.run(
        runner.Config(
            split="dev",
            max_usd=1.0,
            out=tmp_path / "out.json",
            bench_dir=tmp_path,
        ),
        audit_fn=lambda nct, *, client, llm, embedder, pdf=None: _result(
            nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False
        ),
        client=None,
        llm=None,
        embedder=None,
    )
    assert result["budget"]["stopped"] is False
    assert result["budget"]["n_trials_not_run"] == 0


def test_budget_stop_names_the_trial_and_lists_trials_not_run(
    tmp_path: Path, capsys
) -> None:
    trials = [_trial_row(f"NCT{i}") for i in range(1, 4)]
    _write_gold(
        tmp_path,
        trials,
        [_outcome_row(f"NCT{i}", "P1", "primary", "MATCHED_EXACT") for i in range(1, 4)],
    )

    def fake(nct, *, client, llm, embedder, pdf=None):
        return _result(
            nct,
            [_decision("MATCHED_EXACT", "P1")],
            discrepant=False,
            usage=Usage(input_tokens=10, output_tokens=5, usd=0.01),
        )

    result = runner.run(
        runner.Config(
            split="dev",
            runs=1,
            max_usd=0.015,
            out=tmp_path / "out.json",
            bench_dir=tmp_path,
        ),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    saved = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert saved["budget"]["stopped"] is True
    assert saved["budget"]["stopped_at_nct"] == "NCT3"
    assert saved["budget"]["trials_not_run"] == ["NCT3"]

    runner.print_markdown(result)
    out = capsys.readouterr().out
    assert "before NCT3" in out
    assert "Trials not run: NCT3" in out


# --- report content ------------------------------------------------------


def test_five_run_stability_block_reports_trials_and_decisions(tmp_path: Path) -> None:
    trials = [_trial_row(f"NCT{i}") for i in range(1, 4)]
    _write_gold(
        tmp_path,
        trials,
        [_outcome_row(f"NCT{i}", "P1", "primary", "MATCHED_EXACT") for i in range(1, 4)],
    )
    state = {"n": 0}

    def fake(nct, *, client, llm, embedder, pdf=None):
        if nct != "NCT1":
            return _result(nct, [_decision("MATCHED_EXACT", "P1")], discrepant=False)
        state["n"] += 1
        category = "MATCHED_EXACT" if state["n"] % 2 else "MISSING_PRIMARY"
        return _result(nct, [_decision(category, "P1")], discrepant=False)

    result = runner.run(
        runner.Config(
            split="dev", runs=5, out=tmp_path / "out.json", bench_dir=tmp_path
        ),
        audit_fn=fake,
        client=None,
        llm=None,
        embedder=None,
    )
    stability = result["stability"]
    assert stability["runs"] == 5
    # Three trials keep one registered-outcome key each; one flips -> 2/3 stable.
    assert stability["outcome_decisions"] == pytest.approx(2 / 3)
    assert stability["trials"] == 1.0


def test_missing_outcome_detection_lists_both_categories(tmp_path: Path) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", source="compare")],
        [
            _outcome_row("NCT1", "P1", "primary", "REPORTED"),
            _outcome_row("NCT1", "S1", "secondary", "MISSING_SECONDARY"),
        ],
    )
    result = runner.run(
        runner.Config(split="dev", out=tmp_path / "out.json", bench_dir=tmp_path),
        audit_fn=lambda nct, *, client, llm, embedder, pdf=None: _result(
            nct,
            [_decision("MATCHED_EXACT", "P1"), _decision("MISSING_SECONDARY", "S1")],
            discrepant=False,
        ),
        client=None,
        llm=None,
        embedder=None,
    )
    missing = result["metrics"]["missing_outcomes"]
    assert missing["MISSING_SECONDARY"]["f1"] == pytest.approx(1.0)
    assert missing["MISSING_PRIMARY"] == {
        "precision": None,
        "recall": None,
        "f1": None,
        "support": 0,
        "predicted": 0,
    }


def test_plan_only_prints_the_plan_and_never_audits(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", open_access="1"), _trial_row("NCT2", open_access="0")],
        [
            _outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT"),
            _outcome_row("NCT2", "P1", "primary", "MATCHED_EXACT"),
        ],
        write_hash=True,
    )
    papers = _papers_dir(tmp_path, ["NCT2"])
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.delenv("TRIALGUARD_LLM_API_KEY", raising=False)
    calls: list[str] = []

    rc = runner.main(
        [
            "--split",
            "all",
            "--full-text",
            "--runs",
            "5",
            "--plan-only",
            "--bench-dir",
            str(tmp_path),
            "--papers-dir",
            str(papers),
        ],
        audit_fn=lambda nct, **kwargs: calls.append(nct),
    )
    assert rc == 0
    assert calls == []
    out = capsys.readouterr().out
    assert out.startswith("PLAN: ")
    assert "trials=2" in out
    assert "runs=5" in out
    assert "audits=10" in out
    assert "oa=1" in out
    assert "pdf=1" in out
    assert "excluded_no_full_text=0" in out


def test_plan_only_still_verifies_the_split_fingerprint(
    tmp_path: Path, capsys
) -> None:
    _write_gold(
        tmp_path,
        [_trial_row("NCT1")],
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
    )
    (tmp_path / "split.sha256").write_text("0" * 64 + "\n", encoding="utf-8")

    with pytest.raises(runner.HoldoutLocked, match="fingerprint mismatch"):
        runner.validate_config(
            runner.Config(split="dev", plan_only=True, bench_dir=tmp_path)
        )

    assert (
        runner.main(["--split", "dev", "--plan-only", "--bench-dir", str(tmp_path)])
        == 2
    )
    captured = capsys.readouterr()
    assert "fingerprint mismatch" in captured.err
    assert "PLAN:" not in captured.out


def test_run_refuses_plan_only_instead_of_auditing_the_holdout(
    tmp_path: Path,
) -> None:
    # run(..., plan_only=True) must never audit: on the PR head it ran the holdout
    # because validate_config skipped the hash check for plan_only.
    _write_gold(
        tmp_path,
        [_trial_row("NCT1", split="holdout")],
        [_outcome_row("NCT1", "P1", "primary", "MATCHED_EXACT")],
        write_hash=True,
    )
    calls: list[str] = []

    with pytest.raises(ValueError, match="plan_only"):
        runner.run(
            runner.Config(
                split="holdout",
                plan_only=True,
                out=tmp_path / "peek.json",
                bench_dir=tmp_path,
            ),
            audit_fn=lambda nct, **kwargs: calls.append(nct),
            client=None,
            llm=None,
            embedder=None,
        )
    assert calls == []
    assert not (tmp_path / "peek.json").exists()
    assert not (tmp_path / "results" / "HOLDOUT_LOCK").exists()


def test_compare_prints_two_result_files_side_by_side(tmp_path: Path, capsys) -> None:
    path_a = tmp_path / "trialguard.json"
    path_b = tmp_path / "baseline.json"
    path_a.write_text(
        json.dumps({"n_trials": 3, "metrics": {"outcome": {"macro_f1": 0.5}}}),
        encoding="utf-8",
    )
    path_b.write_text(json.dumps({"n_trials": 2, "metrics": {}}), encoding="utf-8")
    assert runner.main(["--compare", str(path_a), str(path_b)]) == 0
    out = capsys.readouterr().out
    assert "trialguard" in out
    assert "baseline" in out
    assert "Outcome macro-F1 | 0.500 | n/a" in out
    assert "| Trials scored | 3 | 2 |" in out


def test_compare_surfaces_selection_and_budget_stop_per_arm(
    tmp_path: Path, capsys
) -> None:
    complete = tmp_path / "trialguard.json"
    truncated = tmp_path / "baseline.json"
    complete.write_text(
        json.dumps(
            {
                "n_trials": 3,
                "budget": {
                    "n_trials_selected": 3,
                    "stopped": False,
                    "n_trials_not_run": 0,
                },
                "metrics": {"outcome": {"macro_f1": 0.5}},
            }
        ),
        encoding="utf-8",
    )
    truncated.write_text(
        json.dumps(
            {
                "n_trials": 1,
                "budget": {
                    "n_trials_selected": 3,
                    "stopped": True,
                    "n_trials_not_run": 2,
                },
                "metrics": {"outcome": {"macro_f1": 0.9}},
            }
        ),
        encoding="utf-8",
    )
    assert runner.main(["--compare", str(complete), str(truncated)]) == 0
    out = capsys.readouterr().out
    assert "| Trials selected | 3 | 3 |" in out
    assert "| Trials scored | 3 | 1 |" in out
    assert "| Budget stopped | False | True |" in out
    assert "| Trials not run | 0 | 2 |" in out


def test_an_arm_reported_for_all_arms_is_scored_as_reported():
    decisions = [SimpleNamespace(category="REPORTED_FOR_ALL_ARMS", registered_id="P3")]
    assert runner._registered_predictions(decisions) == {"P3": "MATCHED_EXACT"}
    assert runner._coarse_category("MATCHED_EXACT") == "REPORTED"


def test_a_baseline_characteristic_is_scored_as_not_reported():
    decisions = [
        SimpleNamespace(category="BASELINE_CHARACTERISTIC", registered_id="S1"),
        SimpleNamespace(category="MATCHED_EXACT", registered_id="S2"),
    ]
    assert runner._registered_predictions(decisions) == {"S1": "MISSING_SECONDARY", "S2": "MATCHED_EXACT"}
