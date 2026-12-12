<div align="center">

<h1>TrialGuard</h1>

<p><strong>Deterministic clinical-trial outcome-switching audits over Web UI, REST, and MCP.</strong></p>

<p>
  <a href="https://github.com/Versa03/trialguard/actions/workflows/ci.yml">
    <img src="https://github.com/Versa03/trialguard/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/python-3.12%2B-blue" alt="Python 3.12+">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT">
  </a>
</p>

<p>
  <a href="https://trialguard-8a9u.onrender.com">Live Demo</a> &middot;
  <a href="#mcp">MCP Endpoint</a> &middot;
  <a href="#benchmark">Benchmark</a> &middot;
  <a href="#how-it-works">How It Works</a>
</p>

<img src="docs/architecture.svg" alt="TrialGuard architecture pipeline" width="100%">

</div>

---

## Why TrialGuard

Clinical trials frequently omit pre-registered outcomes, report unprespecified outcomes, or change primary/secondary roles, metrics, and timepoints between registration and publication—the [COMPare project](https://doi.org/10.1186/s13063-019-3173-2) found outcome discrepancies in 58 of 67 trials published in five leading medical journals. Existing automated approaches such as [RegCheck](https://doi.org/10.64898/2026.07.30.26358885) (Cummins et al., medRxiv 2026) let an LLM judge whether an outcome changed; TrialGuard confines the LLM to extraction and decides in deterministic Python.

TrialGuard separates reading from judging: an LLM reads the published paper **without seeing the registry** to extract reported outcomes with verbatim quotes, and pure-Python code canonicalizes, matches, and decides every discrepancy deterministically. **The LLM never decides whether an outcome was switched.**

## Features

- **Blind LLM extraction with quote grounding**: Extracts reported outcomes (`measure`, `metric`, `timepoint_raw`, `reported_role`, `kind`, `quote`, `section`) with zero registry tokens in the prompt, aligns every quote against normalized paper text (`rapidfuzz`, score >= 92), and combines 3 independent samples via deterministic majority consensus.
- **Deterministic pure-Python verdict engine**: Canonicalizes clinical synonyms, inline and curated acronyms, metric classes, composites, and timepoints; enforces hard clinical conflict vetoes; and solves global pooled Hungarian assignment (`scipy.optimize.linear_sum_assignment`) over lexical token F1 + local `BAAI/bge-small-en-v1.5` ONNX embeddings (`fastembed`).
- **Multi-source paper ingestion**: Reads uploaded/local PDFs (`pypdfium2` text + `pdfplumber` tables as Markdown), else Europe PMC open-access JATS XML, else NCBI PMC author manuscripts, else Europe PMC abstracts (`abstract_only` mode suppresses `MISSING_*` verdicts).
- **Registry drift flags**: Inspects ClinicalTrials.gov v2 status dates and flags `REGISTERED_AFTER_COMPLETION` and `REGISTRY_UPDATED_AFTER_PUBLICATION`.
- **Single-container Web UI, REST API, and MCP server**: Serves an interactive UI, `POST /api/audit`, `GET /health`, and a streamable HTTP MCP server at `/mcp` exposing `audit_trial(identifier)`.
- **Permissive dependency tree**: MIT-licensed with a CI license gate blocking AGPL/GPL packages (no PyMuPDF).

## Quickstart

### Try the live demo

- **Web UI**: [https://trialguard-8a9u.onrender.com](https://trialguard-8a9u.onrender.com) (free tier; the first request after idle may cold-start)
- **Health / deployed commit**: `GET https://trialguard-8a9u.onrender.com/health`
- **MCP endpoint**: `https://trialguard-8a9u.onrender.com/mcp`

### Run locally

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Versa03/trialguard.git
cd trialguard
uv sync
cp .env.example .env
# Add your LLM API key to .env (TRIALGUARD_LLM_API_KEY)
uv run uvicorn trialguard.app:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in a browser.

### Environment variables

All configuration variables are listed in [`.env.example`](.env.example):

| Variable | Purpose |
| --- | --- |
| `TRIALGUARD_LLM_API_KEY` | API key for the OpenAI-compatible extraction endpoint |
| `TRIALGUARD_LLM_BASE_URL` | Base URL for the OpenAI-compatible chat completions API |
| `TRIALGUARD_LLM_MODEL` | Model identifier used for blind outcome extraction |
| `TRIALGUARD_LLM_REASONING_EFFORT` | Reasoning effort parameter passed to the extraction model |
| `TRIALGUARD_DAILY_USD_CAP` | Server-side daily LLM spend cap in USD |
| `TRIALGUARD_LLM_PROVIDERS` | Comma-separated OpenRouter provider endpoint tags tried in order |
| `TRIALGUARD_EXTRACT_SAMPLES` | Number of independent extraction samples combined by majority consensus |

## Usage

### Web UI

Open the web UI locally or at [https://trialguard-8a9u.onrender.com](https://trialguard-8a9u.onrender.com). Enter an NCT ID, PMID, PMCID, or DOI (with an optional PDF upload up to 20 MB), or click one of the built-in demo trials. Results show the overall verdict, drift flags, outcome alignment table, verbatim quote cards, per-pair score trace, and JSON/Markdown export.

### REST API

`POST /api/audit` accepts `multipart/form-data` with required form field `identifier` (NCT ID, PMID, PMCID, or DOI) and optional file field `pdf`:

```bash
# Audit an open-access trial by NCT ID, PMID, PMCID, or DOI
curl -X POST https://trialguard-8a9u.onrender.com/api/audit \
  -F "identifier=NCT03876145"

# Audit with a local PDF (up to 20 MB)
curl -X POST https://trialguard-8a9u.onrender.com/api/audit \
  -F "identifier=NCT03876145" \
  -F "pdf=@paper.pdf"

# Check server health and deployed commit
curl https://trialguard-8a9u.onrender.com/health
```

### MCP

TrialGuard exposes a streamable HTTP MCP server at `https://trialguard-8a9u.onrender.com/mcp` with one tool: `audit_trial(identifier)`.

Add it to Claude Code:

```bash
claude mcp add --transport http trialguard https://trialguard-8a9u.onrender.com/mcp
```

Or, for Claude Code's `.mcp.json` (other clients that support streamable HTTP take the same URL in their own config format):

```json
{
  "mcpServers": {
    "trialguard": {
      "type": "http",
      "url": "https://trialguard-8a9u.onrender.com/mcp"
    }
  }
}
```

## How It Works

1. **Resolve (`trialguard/registry.py`)**: Normalizes an NCT ID, PMID, PMCID, or DOI and links trial and publication via ClinicalTrials.gov v2 and Europe PMC, excluding later citing trials whose registration and start dates all follow the paper's publication date.
2. **Registry fetch (`trialguard/registry.py`)**: Pulls pre-registered primary and secondary outcomes, time frames, descriptions, and status dates from ClinicalTrials.gov v2, computing `REGISTERED_AFTER_COMPLETION` and `REGISTRY_UPDATED_AFTER_PUBLICATION` drift flags.
3. **Paper text (`trialguard/paper.py`)**: Parses an uploaded/local PDF (`pypdfium2` body text + `pdfplumber` tables as Markdown, trimming supplementary material), else fetches Europe PMC open-access JATS XML, else fetches the NCBI PMC author manuscript, else falls back to the Europe PMC abstract (`abstract_only`, suppressing `MISSING_*`).
4. **Blind LLM extraction & consensus (`trialguard/extract.py`, `trialguard/textnorm.py`, `trialguard/consensus.py`)**: The only LLM step. Sends only the paper text (zero registry tokens) with a strict JSON schema, aligns each returned quote against normalized paper text (`rapidfuzz` >= 92), and takes a deterministic strict-majority consensus across 3 independent samples.
5. **Canonicalization (`trialguard/canon.py`, `trialguard/data/`)**: Splits multi-timepoint registered outcomes, expands curated clinical synonyms and inline `Full Name (ACR)` definitions, classifies metrics (`binary`, `continuous`, `time_to_event`, `count`), parses timepoints into days, detects composite endpoints, and defines hard clinical conflict vetoes (e.g., overall vs progression-free survival, systolic vs diastolic BP, all-cause vs cardiovascular mortality).
6. **Matching & verdict (`trialguard/verdict.py`, `trialguard/embed.py`)**: Scores each candidate pair with `0.45 * lexical_f1 + 0.55 * cosine` (`BAAI/bge-small-en-v1.5` via `fastembed`, match threshold `0.58`) plus timepoint/metric/role bonuses after applying conflict and cutoff vetoes, then runs global pooled Hungarian assignment (`scipy.optimize.linear_sum_assignment`). Assigns per-outcome categories (`MATCHED_EXACT`, `PRIMARY_DEMOTED`, `SECONDARY_PROMOTED`, `TIMEPOINT_CHANGED`, `METRIC_CHANGED`, `MISSING_PRIMARY`, `MISSING_SECONDARY`, `NEW_PRIMARY`, `NEW_SECONDARY`, `REPORTED_NON_ENDPOINT`, `BASELINE_CHARACTERISTIC`, `REPORTED_FOR_ALL_ARMS`) and computes the trial verdict in pure Python.

## Benchmark

The gold set in [`bench/`](bench/) is built from COMPare's public per-trial assessment sheets with a locked, journal-stratified dev/holdout split (`bench/split.sha256`). The holdout split is guarded by a lock file (see the disclosed reruns below).

> **Gold labels are coarse.** COMPare marks each registered outcome only as reported or missing. This benchmark does not test detection of demoted or promoted primary outcomes, nor timepoint or metric changes; TrialGuard's fine verdicts are collapsed to those two categories before scoring.

```bash
# TrialGuard on dev full-text trials (5 runs)
uv run python run_benchmark.py --split dev --full-text --runs 5

# LLM-only baseline on the same trials
uv run python run_benchmark.py --split dev --full-text --runs 5 --baseline

# Print the plan (which trials run, and from which text source) without calling the LLM
uv run python run_benchmark.py --split dev --full-text --plan-only
```

### Dev set (used for tuning) — N = 6 full-text trials, 31 outcome decisions, 5 runs

> **Reproducing N = 6:** 3 dev trials have open-access full text and run from a fresh clone. The other 3 (NCT01372748, NCT01623180, NCT02201940) need their publisher PDFs placed at `data/papers/<NCT>.pdf`; the PDFs are copyrighted and gitignored, so without them `--plan-only` reports `oa=3 pdf=0` and the run covers 3 trials.

| Metric | TrialGuard | LLM-only baseline |
| --- | ---: | ---: |
| Outcome macro-F1 | 0.446 | 0.385 |
| Novel-count MAE | 5.17 | 6.67 |
| Outcome-decision stability | 0.785 | 0.882 |
| Trial stability | 1.00 | 1.00 |
| Quote alignment | 0.99 | n/a |
| USD / paper / run | 0.0047 | 0.00042 |

> **Dev result files:** [`bench/results/dev-fulltext.json`](bench/results/dev-fulltext.json) and [`bench/results/dev-fulltext-baseline.json`](bench/results/dev-fulltext-baseline.json), with the run logs alongside. Recompute macro-F1 and novel-count MAE with `uv run python scripts/compare_common_trials.py bench/results/dev-fulltext.json bench/results/dev-fulltext-baseline.json`, and the stability and cost rows with `uv run python run_benchmark.py --compare bench/results/dev-fulltext.json bench/results/dev-fulltext-baseline.json`.

### Holdout (not used for tuning)

12 holdout trials have full text; 11 more are paywalled and excluded. TrialGuard's reported run (run 3, commit `811e431`) scored 8 of the 12: the other 4 hit network read timeouts mid-run and were skipped. The baseline scored all 12. The first table compares both on the same 8 trials (`scripts/compare_common_trials.py`).

| Same 8 trials, 21 outcome decisions | TrialGuard | LLM-only baseline |
| --- | ---: | ---: |
| Outcome macro-F1 | 0.596 | **0.771** |
| Novel-count MAE | 10.0 | **5.1** |
| Trial-level balanced accuracy / MCC | 1.00 / 1.00 | 1.00 / 1.00 |

> The 1.00 trial-level scores on these 8 trials rest on **1 discrepant trial out of 8** (NCT00756600); the other 7 are non-discrepant in both gold and prediction. Both methods identify that one trial correctly.

| Each side's full holdout run | TrialGuard (N = 8) | LLM-only baseline (N = 12) |
| --- | ---: | ---: |
| Outcome-decision stability (5 runs) | 0.735 | 0.838 |
| Trial stability (5 runs) | 1.00 | 1.00 |
| Quote alignment | 0.986 | n/a |
| USD / paper / run | 0.0054 | 0.00057 |

**On the holdout, the LLM-only baseline beats TrialGuard on outcome-level accuracy.** Both get every trial-level verdict right. TrialGuard's main error is `MISSING_SECONDARY`: 5 predicted, 0 of 2 correct, the same weakness the dev set showed.

> **Holdout reruns, disclosed:** the holdout ran three times for TrialGuard with no change to extraction or scoring. Run 1 (`holdout-fulltext-run1-epmc-outage.json`) and run 2 (`holdout-fulltext-run2-epmc-503.json`) lost 7 and 9 of the 12 trials to Europe PMC returning HTTP 502/503. We then added retries for brief upstream failures (PR #26) and committed in advance to reporting run 3 whatever it showed. The baseline ran once. All four result files and `bench/results/HOLDOUT_LOCK` are in the repo.

> **Commit provenance:** the dev numbers describe `4f09980`; the holdout numbers describe `811e431`. Later commits changed behaviour (fixes after the holdout) and were not re-benchmarked, and the holdout is never rerun.

> **Notes**: No confidence intervals are reported because N is too small. Paywalled papers without accessible full text (open-access XML or a local PDF under `data/papers/<NCT>.pdf`) are excluded from full-text runs.

## Development

```bash
# Offline unit test suite
uv run pytest -q

# Full test suite including local FastEmbedder integration tests (matches CI)
TRIALGUARD_EMBED_TESTS=1 uv run pytest -q

# License gate: verify zero AGPL/GPL dependencies (matches CI)
uv run pip-licenses --fail-on="GNU Affero General Public License v3 (AGPLv3);GNU Affero General Public License v3 or later (AGPLv3+);GNU General Public License v3 (GPLv3);GNU General Public License v2 (GPLv2);GNU General Public License v3 or later (GPLv3+)" --partial-match
```

## Project Layout

```text
trialguard/
├── app.py           # FastAPI app, REST /api/audit, /health, /mcp streamable HTTP server
├── pipeline.py      # End-to-end audit orchestration and K-sample consensus runner
├── registry.py      # NCT/PMID/PMCID/DOI resolution, ClinicalTrials.gov v2 fetch, drift flags
├── paper.py         # PDF (pypdfium2 + pdfplumber), Europe PMC XML, NCBI PMC, abstract fallback
├── llm.py           # OpenAI-compatible structured-output client and usage/cost accounting
├── extract.py       # Blind LLM outcome extraction prompt and schema validation
├── textnorm.py      # Text normalization and rapidfuzz quote alignment
├── consensus.py     # Deterministic strict-majority consensus across extraction samples
├── canon.py         # Clinical canonicalization, inline/curated acronyms, timepoints, conflicts
├── embed.py         # Local BAAI/bge-small-en-v1.5 ONNX embedder via fastembed
├── verdict.py       # Pooled Hungarian matcher and deterministic verdict engine
├── baseline.py      # LLM-only baseline used in benchmark comparisons
├── metrics.py       # Benchmark metrics (macro-F1, MAE, balanced accuracy, MCC, stability)
├── guard.py         # Per-IP rate limiter and daily USD budget cap
├── models.py        # Shared frozen Pydantic data contracts
├── data/            # Curated synonyms, metric rules, conflict vetoes, composite definitions
└── static/          # Web UI (HTML/CSS/JS) and cached demo payload
bench/               # COMPare importer, gold CSVs, split generator, split.sha256
docs/                # Architecture diagram and slice contracts
tests/               # Offline unit tests, integration tests, and recorded fixtures
run_benchmark.py     # Reproducible benchmark CLI with holdout lock and budget guard
```

## Limitations

- **ClinicalTrials.gov only**: Other trial registries (ISRCTN, EudraCT, ANZCTR, etc.) are not supported.
- **No registry version-history diffs**: ClinicalTrials.gov internal history endpoints are not publicly accessible; TrialGuard compares against the current registry entry and flags post-publication updates.
- **Paywalled papers**: Without open-access full text or a user-supplied PDF, TrialGuard falls back to abstract-only mode and suppresses `MISSING_*` verdicts; paywalled papers without full text are excluded from full-text benchmarks.
- **Small benchmark N, and no win yet**: dev covers 6 full-text trials (31 outcome decisions) and the holdout 8 scored trials (21 decisions), with no confidence intervals. TrialGuard leads the baseline on dev but trails it on the holdout. While the verdict engine is byte-identical given its inputs, end-to-end recall and stability still depend on the extraction LLM.
- **Neutral reporting only**: TrialGuard reports structural discrepancies between registry entries and published text and never infers intent or alleges misconduct.

## License & Acknowledgements

Licensed under the [MIT License](LICENSE). All runtime and development dependencies are checked in CI against AGPL/GPL licenses (no PyMuPDF).

- Built for **Agent Stack 48, Track 01 (Specialized AI Agents)**.
- Benchmark gold labels are derived from the [COMPare project](https://doi.org/10.1186/s13063-019-3173-2) (Goldacre et al., *Trials* 2019;20:118) public assessment sheets.
- Prior art: [RegCheck](https://doi.org/10.64898/2026.07.30.26358885) (Cummins et al., medRxiv 2026).
