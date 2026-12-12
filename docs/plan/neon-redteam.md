# TrialGuard Red-Team Review (`merged_prd.md`)

**Bottom line:** Repositioning against RegCheck and collapsing to one container are right, but the plan fails on license compliance, an untrue determinism claim, an invalid benchmark, and a broken solo schedule.

---

## 12 Concrete Failure Modes

### 1. Licence — PyMuPDF breaks your MIT repo (H)
**Failure:** D8 bans RegCheck code because "AGPL conflicts with an MIT repo," yet FR-3 and §6 mandate **PyMuPDF**, which is **AGPL-3.0**. Hosting PyMuPDF triggers AGPL §13 network copyleft, invalidating an MIT submission.
**Fix:** Replace PyMuPDF with `pypdfium2` (Apache-2.0/BSD) or `pdfplumber`/`pypdf` (MIT/BSD). Add `pip-licenses --fail-on="AGPL;GPL"` to CI at H1.

### 2. RegCheck Positioning — "100 identical runs" is false end-to-end (H)
**Failure:** §1/§3 promise byte-identical output on every run; §10 demos 3 identical reruns. False: FR-4 calls a live LLM extractor (non-deterministic even at `temperature=0`); FR-6 only tests cached JSON ("0 network calls").
**Fix:** Claim *"deterministic verdict engine given extracted claims."* Measure **end-to-end** 5-run stability (live FR-4 included) vs. LLM-only and report the variance gap.

### 3. Benchmark Validity — Base-rate trap + tiny N break the RegCheck bar (H)
**Failure:** COMPare is 86.6% `DISCREPANT` (58/67). On an N=10–20 holdout (1–3 `CONSISTENT`), predicting `DISCREPANT` always scores ~85–90%—matching RegCheck's 85.6% with zero skill. At N=15, one trial swings accuracy 6.7 points, and RegCheck used 62 trials plus protocols.
**Fix:** Lead with **outcome-level macro-F1** and **count MAE** (~200–400 decisions) plus trial balanced accuracy/MCC. Drop "within 5 pts of RegCheck"; compare head-to-head against your LLM-only baseline on identical trials.

### 4. Dependencies & Accuracy — Missing CT.gov history (D3) corrupts COMPare labels (H)
**Failure:** D3 confirmed CT.gov history returns 403, so TrialGuard diffs 2015–2016 papers against **2026** registries. Sponsors amended many COMPare entries post-publication (often *because* of COMPare), creating false negatives. FR-2's `studyFirstPostDate > primaryCompletionDate` also misses pre-completion entries edited post-completion.
**Fix:** Check the free **AACT** archive (`ctti-clinicaltrials.org`) or Wayback for pre-publication records; otherwise exclude trials with `lastUpdatePostDate` after publication (or report label-drift bounds). Add `lastUpdatePostDate > primaryCompletionDate` to FR-2.

### 5. Dependencies & Benchmark — Paywalls (D5) + manual labels (D6) stall H3–H7 (H)
**Failure:** Most COMPare papers (NEJM/Lancet/JAMA/BMJ/Annals) are paywalled. Without institutional access, you cannot legally collect 20–30 PDFs, and OA COMPare trials may be <20. Manual transcription (8 min/trial) burns 4h of 47h.
**Fix:** Before H0, audit PMC author-manuscript availability across the 67 trials and check COMPare's *Trials* 2019 supplementary tables for structured labels. If legal CT.gov+PDF COMPare trials <20, lock an OA PMC RCT corpus before kickoff.

### 6. Accuracy — Exact substring quotes (FR-4) + PDF noise crush recall (H)
**Failure:** Two-column PDFs emit line-break hyphens (`myocar-\ndial`), ligatures, en-dashes, and scrambled tables. LLMs normalize quotes, so exact substring matching drops valid outcomes and fails FR-4's 100% gate; table-only outcomes vanish.
**Fix:** Normalize both texts (NFKC, collapse whitespace, rejoin hyphen wraps) and align deterministically via `rapidfuzz` (≥92%, storing offsets). Extract tables with `pdfplumber.extract_tables()` as Markdown rows for FR-4.

### 7. Accuracy — General embeddings + 1-to-1 Hungarian mishandle clinical endpoints (M)
**Failure:** `bge-small-en-v1.5` is non-biomedical and scores clinically distinct endpoints high ("all-cause" vs. "cardiovascular mortality"; "systolic" vs. "diastolic BP"), masking switches. One-to-one Hungarian matching flags composite sub-components (MACE vs. MI/stroke/death) as `NEW_*` and summarized timepoints as `MISSING_*`.
**Fix:** Use a biomedical ONNX encoder (SapBERT/PubMedBERT) or deterministic head-noun conflict rules (`all-cause` ≠ `cardiovascular`, `systolic` ≠ `diastolic`, `overall` ≠ `progression-free`). Exempt components of matched composites from `NEW_PRIMARY`.

### 8. RegCheck Positioning & Accuracy — Cheap extraction may tank recall (M)
**Failure:** RegCheck's $5.94 buys frontier reasoning over protocols + papers (91.2% recall). One Flash/Haiku pass on a 15-page PDF risks ~70–75% recall, capping F1 and turning "100x cheaper" into "cheap and broken."
**Fix:** Measure FR-4 recall on 3 dev trials before finalizing the matcher. If <85%, run 2-pass extraction (Methods/Abstract + Results/Tables)—still <$0.03/paper.

### 9. Demo Risk & Dependencies — HF Spaces sleep, ephemeral SQLite, `/mcp` proxy breaks (H)
**Failure:** Free HF Spaces sleep (1–3 min cold start if ONNX downloads at boot), reset SQLite on restart, may gate free Docker Spaces on new accounts, and proxy `/mcp` (SSE buffering/timeouts).
**Fix:** Bake ONNX weights and read-only `benchmark.db` into the Docker image. Test `/mcp` on `*.hf.space` at H3, keep Fly.io ready as fallback, and add a free uptime ping.

### 10. Demo Risk — PDF upload friction ruins live judge testing (M)
**Failure:** Judges won't have an RCT PDF ready; pasting a paywalled COMPare NCT drops into `ABSTRACT_ONLY` mode with 0 `MISSING_PRIMARY` flags, looking broken.
**Fix:** Ship 3 one-click buttons: (1) cached COMPare trial (<1s), (2) verified live uncached OA PMC trial (no PDF needed), and (3) downloadable sample OA PDF beside the upload box.

### 11. Hackathon Rules — Pre-kickoff data grey zone + non-reproducible benchmark (M)
**Failure:** Committing a pre-built `gold.csv` at H0 risks "zero pre-kickoff code" scrutiny; omitting paywalled PDFs blocks judges from re-running `run_benchmark.py`.
**Fix:** Confirm data rules at Q&A, keep all commits post-17:00 CET, and add `run_benchmark.py --oa-only` (≥10 OA PMCIDs) that reproduces out of the box.

### 12. Time Budget — Inverted gate + self-defeating cut order (H)
**Failure:** G2 ("full pipeline on 1 trial end to end") sits at H14 *before* FR-5/FR-6 exist (H14–H18). Cutting MCP (FR-9) on a 2h slip (§8) deletes one of your 3 core advantages over RegCheck.
**Fix:** Move G2 to H18. Cut FR-7 (letter) and inline quote highlighting first; protect a minimal 1-tool `audit_trial` MCP endpoint.

---

## Cost Check: Is ≤ USD 0.06/paper Realistic?

**Yes—with guardrails; easy to blow.**
- 12-page RCT (references stripped): **~15k input tokens**; 20 outcomes + quotes: **~3k output tokens**; FR-7 letter: **~2k in / ~0.6k out**.
- **Gemini 2.5 Flash** ($0.30/1M in, $2.50/1M out, **thinking OFF**): `(15k×0.30 + 3k×2.50)/1e6 = $0.012` + letter `$0.002` = **$0.014/paper** (~$0.025 with 2-pass extraction).
- **Claude Haiku 5.5** ($0.10/$0.50 per 1M ≤100k): **$0.003/paper**.
- **Traps:** Gemini **thinking ON** (+10k thinking tokens at $2.50–$3.50/1M → **~$0.05/paper** before retries) or **Haiku 4.5** ($1.00/$5.00 → **$0.035/paper**, >$0.06 after 1 retry).
- **Fix:** Hard-disable thinking tokens, cap retries at 1, log exact USD in FR-10.

---

## Hour-by-Hour Gates: Realistic for One Builder?

**No.**
1. **H11–H14 (G2):** Broken dependency—matcher isn't built until H18.
2. **H24–H27 (3h):** Transcribing 10–20 holdout trials (1.5–2.7h) leaves <1h for dev tuning. Cap at N=20 (8 dev / 12 holdout) unless supplementary tables automate ingestion.
3. **H30–H33 (3h):** Full UI + quote highlighting + exports + FR-7 won't fit in 3h, and **6h sleep in 47h** invites submission mistakes. Freeze at **H33**, use quote cards instead of inline highlighting, and take a second 3h sleep before recording.

---

## Missing from the Submission Checklist

Beyond public MIT repo, live URL, ≤5-min MP4/MOV (<300 MB), PDF slides, and cover image:
1. **Dependency license audit** (remove AGPL PyMuPDF).
2. **Live API key protection & rate limiting** (prevent judge 429s/budget burn and `.env` leaks).
3. **README judge quickstart** (live URL, 1-click steps, `/mcp` URL + Claude Code snippet, `.env.example`).
4. **Media check** (confirm cover dimensions; encode H.264/AAC ≤100 MB for fast upload; verify playback post-upload).
5. **Portal metadata** (Track 01 selection, architecture diagram, confirmed 16:00 vs. 17:00 CET deadline).
