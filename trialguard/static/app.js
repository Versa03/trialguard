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
  REPORTED_NON_ENDPOINT: "Reported · non-endpoint",
  BASELINE_CHARACTERISTIC: "Baseline characteristic",
  REPORTED_FOR_ALL_ARMS: "Reported · all arms together",
};

const SOURCE_LABEL = {
  oa_xml: "open-access XML full text",
  author_manuscript: "PMC author manuscript full text",
  pdf: "PDF full text",
  abstract_only: "abstract only",
};

const state = { result: null, openRow: -1, benchmarkLoaded: false };

/* ---------------- tabs ---------------- */

function initTabs() {
  $$(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$(".tab").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", String(active));
      });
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
      ? `${esc(fmtUsd(u.usd))} · ${esc(u.input_tokens ?? 0)} in / ${esc(u.output_tokens ?? 0)} out tokens`
      : "—";
  const reported = result.reported || [];
  const aligned = reported.filter((r) => r.quote_start != null).length;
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
      <span>Quotes aligned <strong>${esc(aligned)} of ${esc(reported.length)}</strong></span>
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
  if (decision.category === "BASELINE_CHARACTERISTIC") {
    return `<span class="sub">Presented only in the paper's baseline characteristics, not as an outcome</span>`;
  }
  const rep = result.reported?.[decision.reported_index];
  if (!rep) return `<span class="sub">—</span>`;
  const o = rep.outcome || {};
  const subs = [];
  if (decision.category === "REPORTED_FOR_ALL_ARMS") subs.push("one report for all arms, shared with the matched sibling arm");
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
        <td><button type="button" class="row-toggle" aria-expanded="false" aria-controls="detail-${i}">${categoryChip(d)}</button></td>
        <td class="outcome-cell">${registeredCell(result, d)}</td>
        <td class="outcome-cell">${reportedCell(result, d)}</td>
        <td class="num absorbed-count">${absorbed ? absorbed : "—"}</td>
      </tr>`;
    })
    .join("");
  state.openRow = -1;
}

// One delegated listener for the lifetime of the page: renderTable replaces the rows, not the tbody.
function initTable() {
  $("#decision-table tbody").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-index]");
    if (tr) toggleRow(tr, Number(tr.dataset.index));
  });
}

function toggleRow(tr, idx) {
  const tbody = tr.parentElement;
  const open = state.openRow === idx;
  state.openRow = open ? -1 : idx;
  $$("tr[data-index]", tbody).forEach((r) => {
    const isOpen = Number(r.dataset.index) === state.openRow;
    r.classList.toggle("is-open", isOpen);
    const btn = $(".row-toggle", r);
    if (btn) btn.setAttribute("aria-expanded", String(isOpen));
  });
  $$(".detail-row", tbody).forEach((r) => r.remove());
  if (state.openRow >= 0) {
    tr.insertAdjacentHTML("afterend", detailRowHtml(state.result, state.openRow));
    tr.nextElementSibling.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function detailRowHtml(result, idx) {
  const d = result.decisions[idx];
  const rep = result.reported?.[d.reported_index];
  const reg = (result.registry?.outcomes || []).find((o) => o.id === d.registered_id);
  const heading = esc(rep?.outcome?.measure || reg?.measure || d.category);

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

  return `<tr class="detail-row" id="detail-${idx}"><td colspan="4">
    <div class="detail-inner">
      <h3 class="detail-heading">${heading}</h3>
      ${quoteCard}
      ${traceCard(d)}
    </div>
  </td></tr>`;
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

function mdCell(value) {
  return String(value ?? "—").replace(/\|/g, "\\|").replace(/\s*\n\s*/g, " ").trim();
}

function toMarkdown(result) {
  const lines = [];
  const nct = result.ids?.nct_id || result.registry?.nct_id || "trial";
  lines.push(`# TrialGuard audit — ${nct}`, "");
  lines.push(`**Verdict:** ${result.discrepant ? "DISCREPANT" : "CONSISTENT"}`);
  lines.push(`**Paper source:** ${mdCell(result.paper_source)}`);
  if (result.usage?.usd != null) {
    lines.push(`**Cost:** $${Number(result.usage.usd).toFixed(4)} (${mdCell(result.usage.input_tokens)} in / ${mdCell(result.usage.output_tokens)} out tokens)`);
  }
  const reportedAll = result.reported || [];
  const alignedCount = reportedAll.filter((r) => r.quote_start != null).length;
  lines.push(`**Quotes aligned:** ${alignedCount} of ${reportedAll.length}`);
  lines.push("", "| Verdict | Registered | Reported |", "|---|---|---|");
  for (const d of result.decisions) {
    const reg = (result.registry?.outcomes || []).find((o) => o.id === d.registered_id);
    const rep = result.reported?.[d.reported_index];
    const regText = reg ? `${reg.id} ${reg.role}: ${reg.measure}` : "—";
    const repText = rep ? rep.outcome.measure || "—" : d.category === "BASELINE_CHARACTERISTIC" ? "baseline table only" : "—";
    lines.push(`| ${mdCell(CATEGORY_LABEL[d.category] || d.category) + (d.major ? " ★" : "")} | ${mdCell(regText)} | ${mdCell(repText)} |`);
    if (rep?.outcome?.quote) {
      lines.push(`| | | > “${mdCell(rep.outcome.quote)}” (§ ${mdCell(rep.outcome.section)}, quote score ${mdCell(rep.quote_score)}) |`);
    }
    if (d.trace) {
      const t = d.trace;
      lines.push(`| | | trace: base ${mdCell(t.base)} (lex ${mdCell(t.lexical_f1)} · cos ${mdCell(t.cosine)}) + tp ${mdCell(t.timepoint_bonus)} + metric ${mdCell(t.metric_bonus)} + role ${mdCell(t.role_bonus)} = ${mdCell(t.total)}${t.vetoed_by ? ` · vetoed by ${mdCell(t.vetoed_by)}` : ""} |`);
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

function benchScalar(v) {
  if (v == null) return "—";
  if (typeof v === "object") return esc(JSON.stringify(v));
  return esc(String(v));
}

function benchValueHtml(v) {
  if (v == null) return "—";
  if (Array.isArray(v)) {
    if (v.length && v.every((x) => x && typeof x === "object" && !Array.isArray(x))) {
      const keys = [...new Set(v.flatMap((o) => Object.keys(o)))];
      const head = keys.map((k) => `<th>${esc(k)}</th>`).join("");
      const body = v
        .map((o) => `<tr>${keys.map((k) => `<td>${benchScalar(o[k])}</td>`).join("")}</tr>`)
        .join("");
      return `<table class="bench-sub"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
    }
    return v.length ? v.map(benchScalar).join(", ") : "—";
  }
  if (typeof v === "object") {
    const items = Object.entries(v)
      .map(([k, val]) => `<dt>${esc(k)}</dt><dd>${benchValueHtml(val)}</dd>`)
      .join("");
    return `<dl class="bench-kv">${items}</dl>`;
  }
  return esc(String(v));
}

function renderBenchmark(data, body) {
  // Render headline metrics generically: flatten one level of nesting into rows.
  const rows = [];
  const label = (k) => k.replace(/_/g, " ");
  const walk = (obj, prefix) => {
    for (const [k, v] of Object.entries(obj || {})) {
      const key = prefix ? `${prefix} · ${label(k)}` : label(k);
      if (v && typeof v === "object" && !Array.isArray(v)) walk(v, key);
      else rows.push([key, v]);
    }
  };
  walk(data, "");
  body.innerHTML = `<div class="card"><table class="bench-table">
    <thead><tr><th>Metric</th><th>Value</th></tr></thead>
    <tbody>${rows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${benchValueHtml(v)}</td></tr>`).join("")}</tbody>
  </table></div>`;
}

/* ---------------- boot ---------------- */

document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  initForm();
  initDemos();
  initTable();
  initExport();
});
