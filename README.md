---
title: TrialGuard
emoji: 🔬
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
license: mit
short_description: Deterministic audits of clinical-trial outcome switching
---

# TrialGuard

Deterministic audits for clinical-trial **outcome switching**: does a published trial report the outcomes it pre-registered on ClinicalTrials.gov?

An LLM reads the paper *without* seeing the registry and extracts reported outcomes with quotes. Pure-Python code matches them to the registered outcomes and decides every discrepancy (missing, newly added, demoted, promoted, timepoint or metric changed). The LLM never makes the verdict.

Built during Agent Stack 48 (Track 01, Specialized AI Agents), Dec 11–13 2026. Plan: [docs/plan/trialguard-prd-and-build-plan.pdf](docs/plan/trialguard-prd-and-build-plan.pdf).

Prior art: RegCheck (Cummins et al., medRxiv 2026, doi:10.64898/2026.07.30.26358885) automates the same task with LLM judgement. TrialGuard makes the verdict deterministic, targets ~1/100th the cost per paper, and exposes it over MCP.

Live: https://trialguard-8a9u.onrender.com (MCP endpoint: `/mcp`, streamable HTTP)

## Run locally

```bash
uv sync
uv run uvicorn trialguard.app:app --reload
uv run pytest -q
```

## License

MIT
