# Benchmark gold set

Labels are transcribed by hand from COMPare (compare-trials.org). `make_template.py` prefills registry ids and metadata only; every `gold_*` cell is human judgement.

1. Run `uv run python bench/make_template.py NCT01234567` to append blank rows to `gold_trials.csv` and `gold_outcomes.csv`. It never sets `split`; that is `split.py`'s job. It exits non-zero if any fetch failed and writes no partial rows for that trial.
2. For each registered outcome row, read COMPare's per-outcome assessment and set `gold_category` (exactly one of the seven registered-outcome categories):
   - reported as registered (same role, metric and timepoint) -> `MATCHED_EXACT`
   - not reported at all -> `MISSING_PRIMARY` for a primary row, `MISSING_SECONDARY` for a secondary row
   - primary reported as secondary -> `PRIMARY_DEMOTED`; secondary reported as primary -> `SECONDARY_PROMOTED`
   - reported at a different timepoint -> `TIMEPOINT_CHANGED`; reported as a different metric -> `METRIC_CHANGED`
   - `NEW_PRIMARY` / `NEW_SECONDARY` are never valid here: novel outcomes are counts (step 3).
3. Novel outcomes COMPare flags as added are counts, not rows: set non-negative `gold_new_primary` / `gold_new_secondary` in `gold_trials.csv`.
4. Set `gold_discrepant=1` exactly when at least one of `PRIMARY_DEMOTED`, `SECONDARY_PROMOTED`, `MISSING_PRIMARY`, `NEW_PRIMARY`, or `METRIC_CHANGED` applies to a primary outcome (the engine's major set), otherwise `0`. Secondary-only discrepancies do **not** set it, even though COMPare may call the trial discrepant.
5. Run `uv run python bench/split.py` once (it refuses to overwrite an existing `split.sha256` unless `--force`), commit the resulting `split.sha256`, and never tune against the holdout split.

## Precedence when an outcome changes in more than one way

Match the engine: **role change > metric change > timepoint change**. An outcome that is demoted *and* retimed is `PRIMARY_DEMOTED`; one whose metric *and* timepoint changed is `METRIC_CHANGED`; `MATCHED_EXACT` only when nothing changed.

## Edge cases

- **Multi-timepoint registered outcomes**: one row per registered outcome, not per timepoint. If the paper reports it at *any* registered timepoint, it is reported (`MATCHED_EXACT` if that timepoint matches, otherwise `TIMEPOINT_CHANGED`); `MISSING_*` only when no registered timepoint is reported.
- **Composites**: label the registered composite as a single row. A paper that reports only a component does not count as reporting the composite unless it presents the composite result itself.
- **Unspecified reported role**: treat a role-less reported outcome as consistent with the registered role it matches; do not invent a promotion or demotion.

`--source` records provenance: `compare` for a COMPare-labelled trial, `oa_fallback` for a hand-labelled open-access trial used when COMPare has no usable full text.

## Running and reading the benchmark

`uv run python run_benchmark.py --split dev --runs 5` (headline numbers never use raw accuracy). Any run that selects holdout trials — `--split holdout` **or** `--split all` — writes `bench/results/HOLDOUT_LOCK` immediately before the first paid audit call and refuses to run again unless `--i-know-holdout-is-final`; the flag is recorded in the lock and the results JSON. The holdout is one evaluation with two slots: TrialGuard and the `--baseline` LLM-only run are each allowed exactly once, recorded append-only, and a forced rerun is appended (never overwritten). The lock and the results JSON also record `gold_sha256`, a content hash over both gold CSVs, so a label edit after freezing is detectable. `split.sha256` is verified against `gold_trials.csv` before every run.

Headline metrics cover every non-`abstract_only` trial. `abstract_only` fallbacks suppress `MISSING_*` by design, so they are reported separately and excluded from the headline. Trials flagged `REGISTRY_UPDATED_AFTER_PUBLICATION` stay in the headline and are also reported as a separate no-drift subset (posting results bumps `lastUpdatePostDate`, so most trials carry the flag).
