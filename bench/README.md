# Benchmark gold set

The gold set is built from **COMPare**'s public per-trial assessments, not hand
transcription. Every number is produced by a rerunnable script.

> Data: COMPare, compare-trials.org — Goldacre B. et al., *Trials* 2019;20:118 —
> per-trial assessment sheets from [ebmdatalab/compare-trials.org](https://github.com/ebmdatalab/compare-trials.org).
> COMPare assessed 67 trials; 45 assessment sheets are public and 22 are not
> (private or no `spreadsheets/d` link). See `bench/compare/unavailable.json`.

## Building it

1. `uv run python bench/fetch_compare.py` downloads the master sheet and every
   reachable per-trial assessment sheet into `bench/compare/`
   (`master.json`, `sheets/<studyid>.csv`, `unavailable.json`). It is idempotent:
   existing files are kept unless `--refresh` is passed. Unreachable sheets are
   recorded with their HTTP status and never abort the run.
2. `uv run python bench/import_compare.py` writes `bench/gold_trials.csv` and
   `bench/gold_outcomes.csv` (`source=compare`) and
   `bench/compare/mapping.csv`. It replaces every existing `source=compare` row
   and leaves hand-labelled `oa_fallback` rows untouched. It never sets `split`.

The importer also fetches each trial's registered outcomes from CT.gov (the same
code as `make_template.py`) and resolves the DOI of the paper COMPare **actually
assessed**, which is often not the RESULT reference CT.gov's resolver would pick
today (e.g. NCT01410409: COMPare assessed the 2015 NEJM paper
`10.1056/NEJMoa1505467`, while CT.gov resolves to a 2019 follow-up).

## Sheet parsing

A sheet starts with a `Trial Info` block (`Registry ID`, `Trial Link`, `Trial
Title`, …). Rows below `Prespecified Primary Outcome`, `Prespecified Secondary
Outcome` or `Non-prespecified outcome` are numbered outcomes. Column wording
drifted across the 2015 sheets (`table`/`tables`, `elsewhere` misspelt
`elswhere`, four names for the insufficiently-pre-specified column), so headers
are classified by substring rather than position. Study ids may carry a suffix
(`19A`, `19B`, `51A`, `51B`); sheets that share one NCT id are merged.

Status semantics, from COMPare's protocol:

- correctly reported in the main results table, reported elsewhere in the paper,
  or incorrectly reported → **REPORTED**;
- not reported in the journal publication → **MISSING_PRIMARY / MISSING_SECONDARY**;
- insufficiently pre-specified → ignored, unless the same row also carries a
  reporting status (COMPare often ticks it as an annotation next to a real code);
  a row whose only mark is "insufficient" is unclassifiable and gets no gold row.

Each registered timepoint is a separate COMPare row. TrialGuard labels one row
per **registered outcome**: if any mapped timepoint was reported at all, the
outcome is `REPORTED`; only when every mapped row is "not reported" is it
`MISSING_*`.

## Mapping COMPare rows to CT.gov outcomes

COMPare's outcome text and CT.gov's `measure` rarely match verbatim. Each
pre-specified row is scored against same-role registered measures with a
deterministic canonical-token score (`trialguard.canon`): token F1, lifted by a
containment score when both sides have at least two content tokens (one side is
often a verbose CT.gov restatement). Timepoint text is stripped first. Rows below
**0.50** stay unmapped. `bench/compare/mapping.csv` lists every row (including
unmapped ones) with its score so a human can spot-check the mapping.

## Coarse scoring for COMPare trials

COMPare records only *whether* an outcome was reported, not whether the role,
metric or timepoint changed. `gold_outcomes.csv` therefore uses the coarse
`REPORTED` category for `source=compare` trials; hand-labelled `oa_fallback`
trials keep the seven fine-grained registered-outcome categories.

When a trial is `source=compare`, every predicted "reported, but …" verdict
(`MATCHED_EXACT`, `TIMEPOINT_CHANGED`, `METRIC_CHANGED`, `PRIMARY_DEMOTED`,
`SECONDARY_PROMOTED`) is collapsed to `REPORTED` before scoring. `MISSING_*`
stays as it is. The outcome macro-F1 is then over
{`REPORTED`, `MISSING_PRIMARY`, `MISSING_SECONDARY`}. This is the honest
comparison: COMPare cannot distinguish a demotion from an exact match, so the
benchmark must not reward TrialGuard for a distinction the gold set does not make.
The fine-grained path is unchanged for `oa_fallback`, so the richer labels still
work where they exist.

Other COMPare-specific fields:

- `gold_new_secondary` = number of novel outcomes marked "not declared as
  non-prespecified" (or "correctly reported as non-pre-specified" = No).
  COMPare does not record whether a novel outcome was primary or secondary, so
  every novel outcome is counted there and `gold_new_primary` is always `0`.
  The novel-count MAE compares `gold_new_secondary` with the predicted
  `NEW_PRIMARY + NEW_SECONDARY` count.
- `gold_discrepant` is COMPare-level: `1` when any registered primary outcome is
  `MISSING_PRIMARY`, else `0`. For a `source=compare` trial the predicted
  trial-level verdict is "any `MISSING_PRIMARY`".
- Trials whose DOI cannot be pinned (exact normalised title match against
  Crossref/Europe PMC, or a DOI/PII in the trial link) still import with a blank
  `doi`; they are counted in the import summary. `run_benchmark.py` audits the
  gold DOI/PMID when present and records a **NCT-mismatch error** (never a scored
  result) if the resolved paper belongs to a different trial.
- `open_access=1` only when Europe PMC serves full text for the pinned paper's
  PMCID (transient 500s are retried three times with backoff).

## Hand-labelled fallback

`uv run python bench/make_template.py NCT01234567` appends blank rows to
`gold_trials.csv` / `gold_outcomes.csv` for a hand-labelled `oa_fallback` trial.
It never sets `split`; that is `split.py`'s job. It exits non-zero if any fetch
failed and writes no partial rows for that trial.

For each registered outcome row, set `gold_category` (exactly one of the seven
fine registered-outcome categories):

- reported as registered (same role, metric and timepoint) -> `MATCHED_EXACT`
- not reported at all -> `MISSING_PRIMARY` for a primary row, `MISSING_SECONDARY` for a secondary row
- primary reported as secondary -> `PRIMARY_DEMOTED`; secondary reported as primary -> `SECONDARY_PROMOTED`
- reported at a different timepoint -> `TIMEPOINT_CHANGED`; reported as a different metric -> `METRIC_CHANGED`
- `NEW_PRIMARY` / `NEW_SECONDARY` are never valid here: novel outcomes are counts.

Set `gold_new_primary` / `gold_new_secondary` to the number of added outcomes.
Set `gold_discrepant=1` exactly when at least one of `PRIMARY_DEMOTED`,
`SECONDARY_PROMOTED`, `MISSING_PRIMARY`, `NEW_PRIMARY`, or `METRIC_CHANGED`
applies to a primary outcome (the engine's major set), otherwise `0`.
Secondary-only discrepancies do **not** set it.

## Split and holdout

Run `uv run python bench/split.py` once (it refuses to overwrite an existing
`split.sha256` unless `--force`), commit the resulting `split.sha256`, and never
tune against the holdout split.

## Precedence when an outcome changes in more than one way

Match the engine: **role change > metric change > timepoint change**. An outcome
that is demoted *and* retimed is `PRIMARY_DEMOTED`; one whose metric *and*
timepoint changed is `METRIC_CHANGED`; `MATCHED_EXACT` only when nothing changed.

## Edge cases

- **Multi-timepoint registered outcomes**: one row per registered outcome, not per
  timepoint. If the paper reports it at *any* registered timepoint, it is reported
  (`MATCHED_EXACT` if that timepoint matches, otherwise `TIMEPOINT_CHANGED`);
  `MISSING_*` only when no registered timepoint is reported.
- **Composites**: label the registered composite as a single row. A paper that
  reports only a component does not count as reporting the composite unless it
  presents the composite result itself.
- **Unspecified reported role**: treat a role-less reported outcome as consistent
  with the registered role it matches; do not invent a promotion or demotion.

`--source` records provenance: `compare` for an imported COMPare trial,
`oa_fallback` for a hand-labelled open-access trial used when COMPare has no
usable full text.

## Running and reading the benchmark

`uv run python run_benchmark.py --split dev --runs 5` (headline numbers never use
raw accuracy). Any run that selects holdout trials — `--split holdout` **or**
`--split all` — writes `bench/results/HOLDOUT_LOCK` immediately before the first
paid audit call and refuses to run again unless `--i-know-holdout-is-final`; the
flag is recorded in the lock and the results JSON. The holdout is one evaluation
with two slots: TrialGuard and the `--baseline` LLM-only run are each allowed
exactly once, recorded append-only, and a forced rerun is appended (never
overwritten). The lock and the results JSON also record `gold_sha256`, a content
hash over both gold CSVs, so a label edit after freezing is detectable.
`split.sha256` is verified against `gold_trials.csv` before every run.

Headline metrics cover every non-`abstract_only` trial. `abstract_only` fallbacks
suppress `MISSING_*` by design, so they are reported separately and excluded from
the headline. Trials flagged `REGISTRY_UPDATED_AFTER_PUBLICATION` stay in the
headline and are also reported as a separate no-drift subset (posting results
bumps `lastUpdatePostDate`, so most trials carry the flag).
