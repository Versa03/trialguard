# Benchmark gold set

Labels are transcribed by hand from COMPare (compare-trials.org). `make_template.py` prefills registry ids and metadata only; every `gold_*` cell is human judgement.

1. Run `uv run python bench/make_template.py NCT01234567 --split dev` to append blank rows to `gold_trials.csv` and `gold_outcomes.csv`.
2. For each registered outcome row, read COMPare's per-outcome assessment and set `gold_category`:
   - reported as registered (same role, metric and timepoint) -> `MATCHED_EXACT`
   - not reported at all -> `MISSING_PRIMARY` for a primary row, `MISSING_SECONDARY` for a secondary row
   - primary reported as secondary -> `PRIMARY_DEMOTED`; secondary reported as primary -> `SECONDARY_PROMOTED`
   - reported at a different timepoint -> `TIMEPOINT_CHANGED`; reported as a different metric -> `METRIC_CHANGED`
3. Novel outcomes COMPare flags as added are counts, not rows: set `gold_new_primary` / `gold_new_secondary` in `gold_trials.csv`.
4. Set `gold_discrepant=1` when COMPare calls the trial discrepant (at least one major category), otherwise `0`.
5. Run `uv run python bench/split.py` once, commit the resulting `split.sha256`, and never tune against the holdout split.

`--source` records provenance: `compare` for a COMPare-labelled trial, `oa_fallback` for a hand-labelled open-access trial used when COMPare has no usable full text.
