/* TrialGuard UI — vanilla JS. All dynamic text goes through esc() before innerHTML. */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

function esc(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const CATEGORY_LABEL = {
  MATCHED_EXACT: "Matched",
  PRIMARY_DEMOTED: "Primary demoted",
  SECONDARY_PROMOTED: "Secondary promoted",
  TIMEPOINT_CHANGED: "Timepoint changed",
  METRIC_CHANGED: "Metric changed",
  MISSING_PRIMARY: "Missing · primary",
  MISSING_SECONDARY: "Missing · secondary",
  NEW_PRIMARY: "New · primary",
  NEW_SECONDARY: "New · secondary",
};

const SOURCE_LABEL = {
  oa_xml: "open-access XML full text",
  pdf: "PDF full text",
  abstract_only: "abstract only",
};

const state = { result: null, openRow: -1, benchmarkLoaded: false };

/* ---------------- tabs ---------------- */

function initTabs() {
  $$(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$(".tab").forEach((b) => b.classList.toggle("is-active", b === btn));
      $("#panel-audit").hidden = btn.dataset.tab !== "audit";
      $("#panel-benchmark").hidden = btn.dataset.tab !== "benchmark";
      if (btn.dataset.tab === "benchmark") loadBenchmark();
    });
  });
}

/* ---------------- audit ---------------- */

function setStatus(msg) {
  $("#form-status").textContent = msg || "";
}

function showError(msg) {
  const box = $("#error-box");
  box.textContent = msg;
  box.hidden = !msg;
}

function setBusy(busy) {
  $("#audit-btn").disabled = busy;
  $("#progress").hidden = !busy;
}

async function runAudit(formData) {
  showError("");
  setBusy(true);
  try {
    const res = await fetch("/api/audit", { method: "POST", body: formData });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      showError(data.error || `Audit failed (HTTP ${res.status}).`);
      return;
    }
    renderResult(data);
  } catch (err) {
    showError(`Network error: ${err.message}. Is the server running?`);
  } finally {
    setBusy(false);
  }
}

function initForm() {
  $("#audit-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    if (!fd.get("identifier")) return;
    runAudit(fd);
  });
}

function initDemos() {
  $("#demo-cached").addEventListener("click", async () => {
    showError("");
    setStatus("Loading cached audit…");
    try {
      const res = await fetch("/static/demo/NCT03876145.json");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      renderResult(await res.json());
      setStatus("");
      $("#results").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      showError(`Could not load the cached demo: ${err.message}`);
      setStatus("");
    }
  });

  $("#demo-live").addEventListener("click", () => {
    $("#identifier").value = "NCT04336007";
    $("#pdf").value = "";
    $("#audit-form").requestSubmit();
  });
}

/* ---------------- rendering ---------------- */

function fmtUsd(usd) {
  return `$${Number(usd).toFixed(4)}`;
}

function categoryChip(decision) {
  const label = CATEGORY_LABEL[decision.category] || decision.category;
  const cls = decision.major ? "cat major-cat" : decision.category === "MATCHED_EXACT" ? "cat ok-cat" : "cat neutral-cat";
  return `<span class="${cls}">${esc(label)}${decision.major ? " ★" : ""}</span>`;
}

function renderVerdict(result) {
  const counts = new Map();
  let majors = 0;
  for (const d of result.decisions) {
    counts.set(d.category, (counts.get(d.category) || 0) + 1);
    if (d.major) majors += 1;
  }
  const chips = [...counts.entries()]
    .map(([cat, n]) => {
      const major = result.decisions.some((d) => d.category === cat && d.major);
      return `<span class="chip${major ? " major" : ""}">${esc(CATEGORY_LABEL[cat] || cat)} · ${n}</span>`;
    })
    .join("");

  const nct = result.ids?.nct_id || result.registry?.nct_id || "";
  const nctLink = nct
    ? `<a href="https://clinicaltrials.gov/study/${encodeURIComponent(nct)}" target="_blank" rel="noopener">${esc(nct)}</a>`
    : "—";
  const source = SOURCE_LABEL[result.paper_source] || result.paper_source || "unknown";
  const u = result.usage || {};
  const usage =
    u.usd != null
      ? `<strong>${esc(fmtUsd(u.usd))}</strong> · ${u.input_tokens ?? 0} in / ${u.output_tokens ?? 0} out tokens`
      : "—";
  const drift = (result.registry?.drift_flags || []).length
    ? `<div class="drift-flags">Registry drift flags: ${result.registry.drift_flags.map(esc).join(", ")}</div>`
    : "";

  $("#verdict").className = `verdict ${result.discrepant ? "discrepant" : "consistent"}`;
  $("#verdict").innerHTML = `
    <div class="verdict-head">
      <span class="verdict-word">${result.discrepant ? "DISCREPANT" : "CONSISTENT"}</span>
      <span class="section-sub">${result.decisions.length} decisions · ${majors} major</span>
    </div>
    <div class="verdict-meta">
      <span>Trial <strong>${nctLink}</strong></span>
      <span>Paper source <strong>${esc(source)}</strong></span>
      <span>Cost <strong>${usage}</strong></span>
      ${result.ids?.pmid ? `<span>PMID <strong>${esc(result.ids.pmid)}</strong></span>` : ""}
      ${result.ids?.doi ? `<span>DOI <strong>${esc(result.ids.doi)}</strong></span>` : ""}
    </div>
    <div class="category-counts">${chips}</div>
    ${drift}`;

  const banner = $("#abstract-banner");
  if (result.paper_source === "abstract_only") {
    banner.hidden = false;
    banner.textContent = "abstract only, so missing outcomes are not flagged";
  } else {
    banner.hidden = true;
  }
}

function registeredCell(result, decision) {
  const reg = (result.registry?.outcomes || []).find((o) => o.id === decision.registered_id);
  if (!reg) return `<span class="sub">—</span>`;
  const parts = [
    `<span class="id-tag">${esc(reg.id)}</span> ${esc(reg.role)}`,
    `<span class="measure">${esc(reg.measure)}</span>`,
  ];
  const subs = [];
  if (reg.time_frame) subs.push(`time frame: ${esc(reg.time_frame)}`);
  if (reg.description) subs.push(esc(reg.description));
  return parts.join(" ") + (subs.length ? `<span class="sub">${subs.join(" · ")}</span>` : "");
}

function reportedCell(result, decision) {
  const rep = result.reported?.[decision.reported_index];
  if (!rep) return `<span class="sub">—</span>`;
  const o = rep.outcome || {};
  const subs = [];
  if (o.metric) subs.push(`metric: ${esc(o.metric)}`);
  if (o.timepoint_raw) subs.push(`timepoint: ${esc(o.timepoint_raw)}`);
  subs.push(`role: ${esc(o.reported_role || "unspecified")}`);
  if (o.section) subs.push(`§ ${esc(o.section)}`);
  return `<span class="measure">${esc(o.measure || "(untitled)")}</span><span class="sub">${subs.join(" · ")}</span>`;
}

function renderTable(result) {
  const tbody = $("#decision-table tbody");
  tbody.innerHTML = result.decisions
    .map((d, i) => {
      const absorbed = (d.absorbed || []).length;
      return `<tr data-index="${i}" class="${d.major ? "is-major" : ""}">
        <td>${categoryChip(d)}</td>
        <td class="outcome-cell">${registeredCell(result, d)}</td>
        <td class="outcome-cell">${reportedCell(result, d)}</td>
        <td class="num absorbed-count">${absorbed ? absorbed : "—"}</td>
      </tr>`;
    })
    .join("");

  $$("#decision-table tbody tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      const idx = Number(tr.dataset.index);
      state.openRow = state.openRow === idx ? -1 : idx;
      $$("#decision-table tbody tr").forEach((r) => r.classList.toggle("is-open", Number(r.dataset.index) === state.openRow));
      renderDetail(result, state.openRow);
    });
  });
}

function renderDetail(result, idx) {
  const panel = $("#detail");
  if (idx < 0 || idx >= result.decisions.length) {
    panel.hidden = true;
    panel.innerHTML = "";
    return;
  }
  const d = result.decisions[idx];
  panel.hidden = false;

  const rep = result.reported?.[d.reported_index];
  const quoteCard = rep
    ? `<div class="card">
        <h3>Verbatim quote</h3>
        <p class="quote-text">“${esc(rep.outcome.quote)}”</p>
        <div class="quote-meta">
          <span>section: <strong>${esc(rep.outcome.section || "—")}</strong></span>
          <span>quote score: <strong>${esc(rep.quote_score)}</strong></span>
        </div>
      </div>`
    : `<div class="card"><h3>Verbatim quote</h3><p class="no-trace">No reported outcome on this side.</p></div>`;

  panel.innerHTML = quoteCard + traceCard(d);
  panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function traceCard(d) {
  const t = d.trace;
  if (!t) {
    return `<div class="card"><h3>Score trace</h3><p class="no-trace">Unmatched — no candidate pair reached the matcher.</p></div>`;
  }
  const row = (label, val) => `<tr><td>${label}</td><td>${esc(val)}</td></tr>`;
  return `<div class="card">
    <h3>Score trace</h3>
    <table class="trace-table">
      ${row("lexical F1", t.lexical_f1)}
      ${row("cosine", t.cosine)}
      ${row("base = 0.45·lexical + 0.55·cosine", t.base)}
      ${row("timepoint bonus", `+${t.timepoint_bonus}`)}
      ${row("metric bonus", `+${t.metric_bonus}`)}
      ${row("role bonus", `+${t.role_bonus}`)}
      <tr class="trace-total"><td>total</td><td>${esc(t.total)}</td></tr>
    </table>
    ${t.vetoed_by ? `<p class="trace-veto">Vetoed by ${esc(t.vetoed_by)}</p>` : ""}
    <p class="trace-note">base = 0.45 × lexical + 0.55 × cosine; a pair needs base ≥ 0.58 to match.</p>
  </div>`;
}

function renderResult(result) {
  state.result = result;
  state.openRow = -1;
  $("#results").hidden = false;
  $("#error-box").hidden = true;
  renderVerdict(result);
  renderTable(result);
  renderDetail(result, -1);
  $("#results").scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ---------------- export ---------------- */

function download(filename, text, mime) {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function toMarkdown(result) {
  const lines = [];
  const nct = result.ids?.nct_id || result.registry?.nct_id || "trial";
  lines.push(`# TrialGuard audit — ${nct}`, "");
  lines.push(`**Verdict:** ${result.discrepant ? "DISCREPANT" : "CONSISTENT"}`);
  lines.push(`**Paper source:** ${result.paper_source}`);
  if (result.usage?.usd != null) {
    lines.push(`**Cost:** $${Number(result.usage.usd).toFixed(4)} (${result.usage.input_tokens} in / ${result.usage.output_tokens} out tokens)`);
  }
  lines.push("", "| Verdict | Registered | Reported |", "|---|---|---|");
  for (const d of result.decisions) {
    const reg = (result.registry?.outcomes || []).find((o) => o.id === d.registered_id);
    const rep = result.reported?.[d.reported_index];
    const regText = reg ? `${reg.id} ${reg.role}: ${reg.measure}` : "—";
    const repText = rep ? rep.outcome.measure || "—" : "—";
    lines.push(`| ${CATEGORY_LABEL[d.category] || d.category}${d.major ? " ★" : ""} | ${regText} | ${repText} |`);
    if (rep?.outcome?.quote) {
      lines.push(`| | | > “${rep.outcome.quote}” (§ ${rep.outcome.section}, quote score ${rep.quote_score}) |`);
    }
    if (d.trace) {
      const t = d.trace;
      lines.push(`| | | trace: base ${t.base} (lex ${t.lexical_f1} · cos ${t.cosine}) + tp ${t.timepoint_bonus} + metric ${t.metric_bonus} + role ${t.role_bonus} = ${t.total}${t.vetoed_by ? ` · vetoed by ${t.vetoed_by}` : ""} |`);
    }
  }
  return lines.join("\n");
}

function initExport() {
  $("#export-json").addEventListener("click", () => {
    if (!state.result) return;
    const nct = state.result.ids?.nct_id || "audit";
    download(`trialguard-${nct}.json`, JSON.stringify(state.result, null, 2), "application/json");
  });
  $("#export-md").addEventListener("click", () => {
    if (!state.result) return;
    const nct = state.result.ids?.nct_id || "audit";
    download(`trialguard-${nct}.md`, toMarkdown(state.result), "text/markdown");
  });
}

/* ---------------- benchmark ---------------- */

async function loadBenchmark() {
  const body = $("#benchmark-body");
  if (state.benchmarkLoaded) return;
  state.benchmarkLoaded = true;
  try {
    const res = await fetch("/static/bench/results.json");
    if (res.status === 404) {
      body.innerHTML = `<p class="bench-pending">Benchmark pending (runs after feature freeze).</p>`;
      return;
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    renderBenchmark(await res.json(), body);
  } catch (err) {
    body.innerHTML = `<p class="bench-pending">Benchmark unavailable: ${esc(err.message)}</p>`;
  }
}

function renderBenchmark(data, body) {
  // Render headline metrics generically: flatten one level of nesting into rows.
  const rows = [];
  const walk = (obj, prefix) => {
    for (const [k, v] of Object.entries(obj || {})) {
      const key = prefix ? `${prefix} · ${k}` : k;
      if (v && typeof v === "object" && !Array.isArray(v)) walk(v, key);
      else rows.push([key, Array.isArray(v) ? v.join(", ") : String(v)]);
    }
  };
  walk(data, "");
  body.innerHTML = `<div class="card"><table class="bench-table">
    <thead><tr><th>Metric</th><th>Value</th></tr></thead>
    <tbody>${rows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join("")}</tbody>
  </table></div>`;
}

/* ---------------- boot ---------------- */

document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  initForm();
  initDemos();
  initExport();
});
