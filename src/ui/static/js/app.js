/* Nilay Desktop Dashboard — 100% local vanilla JS using bundled Chart.js */

(() => {
  "use strict";

  const state = {
    selectedMonth: "",
    months: [],
    health: null,
    charts: {
      trend: null,
      sentiment: null,
      emotion: null,
    },
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function showBanner(message, type = "info") {
    const el = $("status-banner");
    el.textContent = message;
    el.className = `banner ${type}`;
  }

  function hideBanner() {
    $("status-banner").classList.add("hidden");
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.detail || `Request failed (${resp.status})`);
    }
    return data;
  }

  function getLocalTodayIso() {
    const now = new Date();
    const y = now.getFullYear();
    const m = String(now.getMonth() + 1).padStart(2, "0");
    const d = String(now.getDate()).padStart(2, "0");
    return `${y}-${m}-${d}`;
  }

  function switchTab(target) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === target);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${target}`);
    });

    if (target === "entries") {
      loadEntries();
    } else if (target === "report") {
      loadMonthlyReport();
    } else if (target === "write") {
      const dateInput = $("entry-date-input");
      if (dateInput && !dateInput.value) {
        dateInput.value = getLocalTodayIso();
      }
      const textInput = $("entry-text-input");
      if (textInput) textInput.focus();
    }
  }

  // ------------------------------------------------------------------
  // Tabs
  // ------------------------------------------------------------------
  function initTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
  }

  // ------------------------------------------------------------------
  // Health & Months
  // ------------------------------------------------------------------
  async function loadHealth() {
    const health = await apiFetch("/api/health");
    state.health = health;

    const badge = $("engine-badge");
    if (health.engine_mode === "mock") {
      badge.textContent = "Engine: Mock TagLish Mode";
      badge.className = "pill pill-engine warn";
    } else if (health.model_ready) {
      badge.textContent = `Engine: ONNX INT8 (${health.model_name})`;
      badge.className = "pill pill-engine";
    } else {
      badge.textContent = "ONNX Model Not Exported";
      badge.className = "pill pill-engine warn";
    }

    $("kpi-entries").textContent = `${health.audited_entries} / ${health.total_entries}`;
    $("kpi-entries-sub").textContent =
      health.total_entries === 0
        ? "Import logs to begin"
        : `${health.audit_runs} audit run(s) recorded`;
  }

  async function loadMonths(preferredMonth = null) {
    const data = await apiFetch("/api/months");
    state.months = data.months || [];

    const select = $("month-select");
    const previous = preferredMonth !== null ? preferredMonth : state.selectedMonth;
    select.innerHTML = `<option value="">All Months</option>`;

    state.months.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.month;
      opt.textContent = `${m.month} (${m.audited_count}/${m.entry_count})`;
      select.appendChild(opt);
    });

    const availableValues = state.months.map((m) => m.month);
    if (previous && availableValues.includes(previous)) {
      state.selectedMonth = previous;
    } else if (!state.selectedMonth && state.months.length > 0) {
      const firstDated = state.months.find((m) => m.month !== "undated");
      state.selectedMonth = firstDated ? firstDated.month : "";
    }
    select.value = state.selectedMonth;
  }

  async function loadLastAuditSpeed() {
    const data = await apiFetch("/api/audits?limit=1");
    const latest = (data.audits || [])[0];
    if (!latest) {
      $("kpi-speed").textContent = "—";
      $("kpi-speed-sub").textContent = "No batch audit run yet";
      return;
    }
    const ms = latest.duration_ms ?? 0;
    $("kpi-speed").textContent = ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${ms} ms`;
    $("kpi-speed-sub").textContent = `${latest.entries_processed} entries (${latest.engine_mode})`;
  }

  // ------------------------------------------------------------------
  // Charts & Trends
  // ------------------------------------------------------------------
  function destroyChart(key) {
    if (state.charts[key]) {
      state.charts[key].destroy();
      state.charts[key] = null;
    }
  }

  async function loadTrends() {
    const query = state.selectedMonth
      ? `?month=${encodeURIComponent(state.selectedMonth)}`
      : "";
    const data = await apiFetch(`/api/trends${query}`);

    const hasData = data.audited_entries > 0;
    $("trend-empty").classList.toggle("hidden", hasData && data.series.length > 0);
    $("sentiment-empty").classList.toggle("hidden", hasData);
    $("emotion-empty").classList.toggle("hidden", hasData);

    // Update KPI cards from trends
    if (hasData && data.series.length > 0) {
      const avg =
        data.series.reduce((acc, p) => acc + p.avg_sentiment_score, 0) /
        data.series.length;
      $("kpi-polarity").textContent = `${avg >= 0 ? "+" : ""}${avg.toFixed(2)}`;
      $("kpi-polarity-sub").textContent =
        avg >= 0.15 ? "Net positive tone" : avg <= -0.15 ? "Heavier emotional load" : "Balanced / mixed tone";
    } else {
      $("kpi-polarity").textContent = "—";
      $("kpi-polarity-sub").textContent = "Scale: -1.00 to +1.00";
    }

    if (hasData && data.emotion_breakdown.length > 0) {
      const top = data.emotion_breakdown[0];
      $("kpi-emotion").textContent =
        top.emotion.charAt(0).toUpperCase() + top.emotion.slice(1);
      $("kpi-emotion-sub").textContent = `${top.count} entries (${top.percentage}%)`;
    } else {
      $("kpi-emotion").textContent = "—";
      $("kpi-emotion-sub").textContent = "Across audited entries";
    }

    renderTrendChart(data.series);
    renderSentimentChart(data.sentiment_breakdown, hasData);
    renderEmotionChart(data.emotion_breakdown, hasData);
    renderThemes(data.top_themes);
  }

  function renderTrendChart(series) {
    destroyChart("trend");
    if (!series || series.length === 0 || typeof Chart === "undefined") return;

    const ctx = $("trend-chart").getContext("2d");
    state.charts.trend = new Chart(ctx, {
      type: "line",
      data: {
        labels: series.map((p) => p.date),
        datasets: [
          {
            label: "Sentiment Polarity",
            data: series.map((p) => p.avg_sentiment_score),
            borderColor: "#2c5f5d",
            backgroundColor: "rgba(44, 95, 93, 0.14)",
            fill: true,
            tension: 0.3,
            pointRadius: 5,
            pointHoverRadius: 7,
            pointBackgroundColor: series.map((p) =>
              p.avg_sentiment_score >= 0.15
                ? "#2e7d5b"
                : p.avg_sentiment_score <= -0.15
                ? "#b84a39"
                : "#5e6c84"
            ),
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            min: -1,
            max: 1,
            grid: { color: "#ebe6dc" },
            title: { display: true, text: "Polarity (-1 Negative to +1 Positive)" },
          },
          x: {
            grid: { display: false },
          },
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              afterLabel: (ctxItem) => {
                const pt = series[ctxItem.dataIndex];
                return [
                  `Dominant emotion: ${pt.dominant_emotion}`,
                  `Entries: ${pt.entry_count}`,
                  `Confidence: ${(pt.avg_confidence * 100).toFixed(0)}%`,
                ];
              },
            },
          },
        },
      },
    });
  }

  function renderSentimentChart(breakdown, hasData) {
    destroyChart("sentiment");
    if (!hasData || typeof Chart === "undefined") return;

    const ctx = $("sentiment-chart").getContext("2d");
    state.charts.sentiment = new Chart(ctx, {
      type: "doughnut",
      data: {
        labels: breakdown.map((b) => b.label.toUpperCase()),
        datasets: [
          {
            data: breakdown.map((b) => b.count),
            backgroundColor: ["#2e7d5b", "#7d8b9f", "#b84a39"],
            borderWidth: 2,
            borderColor: "#ffffff",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom" },
        },
      },
    });
  }

  function renderEmotionChart(breakdown, hasData) {
    destroyChart("emotion");
    if (!hasData || !breakdown.length || typeof Chart === "undefined") return;

    const palette = [
      "#2c5f5d",
      "#3f8f7b",
      "#6b8e9b",
      "#d48a3b",
      "#c45d44",
      "#7e6b9c",
      "#9c5267",
      "#5d737e",
    ];
    const ctx = $("emotion-chart").getContext("2d");
    state.charts.emotion = new Chart(ctx, {
      type: "bar",
      data: {
        labels: breakdown.map((b) => b.emotion),
        datasets: [
          {
            label: "Entries",
            data: breakdown.map((b) => b.count),
            backgroundColor: breakdown.map((_, i) => palette[i % palette.length]),
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          y: { beginAtZero: true, ticks: { precision: 0 }, grid: { color: "#ebe6dc" } },
          x: { grid: { display: false } },
        },
      },
    });
  }

  function renderThemes(themes) {
    const container = $("themes-container");
    if (!themes || themes.length === 0) {
      container.innerHTML = `<p class="muted">No recurring themes yet. Run an audit after importing logs.</p>`;
      return;
    }
    container.innerHTML = themes
      .map((t) => {
        const tone =
          t.avg_sentiment_score >= 0.15
            ? "pos"
            : t.avg_sentiment_score <= -0.15
            ? "neg"
            : "";
        return `<span class="theme-chip ${tone}" title="Avg polarity: ${t.avg_sentiment_score}">
          <span>${escapeHtml(t.theme)}</span>
          <span class="theme-count">&times;${t.count}</span>
        </span>`;
      })
      .join("");
  }

  function renderEntryCardHtml(e) {
    const a = e.analysis;
    const badges = a
      ? `<span class="badge badge-${escapeHtml(a.sentiment_label)}">${escapeHtml(a.sentiment_label)} (${a.sentiment_score >= 0 ? "+" : ""}${a.sentiment_score.toFixed(2)})</span>
         <span class="badge badge-emotion">${escapeHtml(a.primary_emotion)}</span>
         <span class="kw-tag">Conf: ${(a.confidence * 100).toFixed(0)}%</span>`
      : `<span class="kw-tag">Unaudited</span>`;

    const kws = a && a.keywords.length
      ? `<div class="entry-keywords">${a.keywords
          .map((k) => `<span class="kw-tag">#${escapeHtml(k)}</span>`)
          .join("")}</div>`
      : "";

    const heading = e.title ? ` — ${escapeHtml(e.title)}` : "";
    const dateLabel = e.entry_date || "Undated";

    return `<article class="entry-item">
      <div class="entry-meta">
        <span class="entry-date">${escapeHtml(dateLabel)}${heading}</span>
        <div class="entry-badges">${badges}</div>
      </div>
      <p class="entry-text">${escapeHtml(e.raw_text)}</p>
      ${kws}
    </article>`;
  }

  // ------------------------------------------------------------------
  // Entries List
  // ------------------------------------------------------------------
  async function loadEntries() {
    const query = state.selectedMonth
      ? `?month=${encodeURIComponent(state.selectedMonth)}&limit=200`
      : `?limit=200`;
    const data = await apiFetch(`/api/entries${query}`);
    $("entries-count-label").textContent = `Showing ${data.entries.length} of ${data.total} entries`;

    const list = $("entries-list");
    if (!data.entries.length) {
      list.innerHTML = `<p class="muted">No journal entries found for this filter.</p>`;
      return;
    }

    list.innerHTML = data.entries.map(renderEntryCardHtml).join("");
  }

  // ------------------------------------------------------------------
  // Direct Journal Entry Creation
  // ------------------------------------------------------------------
  function updateComposerWordCount() {
    const text = ($("entry-text-input").value || "").trim();
    const count = text ? text.split(/\s+/).length : 0;
    $("composer-word-count").textContent = `${count} ${count === 1 ? "word" : "words"}`;
  }

  async function submitDirectEntry(evt) {
    evt.preventDefault();
    const saveBtn = $("save-entry-btn");
    const dateVal = $("entry-date-input").value || getLocalTodayIso();
    const titleVal = ($("entry-title-input").value || "").trim();
    const textVal = ($("entry-text-input").value || "").trim();
    const autoAnalyze = $("entry-auto-analyze").checked;

    if (!textVal) {
      showBanner("Please write something before saving your entry.", "error");
      return;
    }

    saveBtn.disabled = true;
    showBanner("Saving journal entry locally...", "info");
    try {
      const res = await apiFetch("/api/entries", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          entry_date: dateVal,
          title: titleVal || null,
          text: textVal,
          auto_analyze: autoAnalyze,
        }),
      });

      $("latest-saved-card").classList.remove("hidden");
      $("latest-saved-body").innerHTML = renderEntryCardHtml(res.entry);

      if (res.duplicate) {
        showBanner(
          `An identical entry for ${res.entry.entry_date} already exists (deduplicated).`,
          "info"
        );
      } else {
        $("entry-title-input").value = "";
        $("entry-text-input").value = "";
        updateComposerWordCount();
        showBanner(
          res.entry.analysis
            ? `Saved entry for ${res.entry.entry_date} and analyzed (${res.entry.analysis.sentiment_label} / ${res.entry.analysis.primary_emotion}).`
            : `Saved entry for ${res.entry.entry_date} to nilay.db.`,
          "success"
        );
      }

      await refreshAll(res.entry.entry_month);
    } catch (err) {
      showBanner(`Could not save entry: ${err.message}`, "error");
    } finally {
      saveBtn.disabled = false;
    }
  }

  // ------------------------------------------------------------------
  // Monthly Assessment Report (Printable / PDF-Ready)
  // ------------------------------------------------------------------
  async function loadMonthlyReport() {
    const sheet = $("report-sheet");
    const targetMonth =
      state.selectedMonth && state.selectedMonth !== "undated"
        ? state.selectedMonth
        : (state.months.find((m) => m.month !== "undated") || {}).month;

    if (!targetMonth) {
      sheet.innerHTML = `<div class="empty-state">Import dated journal logs and run an audit to generate a monthly assessment report.</div>`;
      return;
    }

    const r = await apiFetch(`/api/reports/monthly/${encodeURIComponent(targetMonth)}`);
    const overall = r.overall_sentiment || { label: "neutral", avg_score: 0, volatility_std: 0 };

    const sentimentRows = (r.sentiment_breakdown || [])
      .map(
        (s) =>
          `<tr><td>${escapeHtml(s.label)}</td><td>${s.count}</td><td>${s.percentage}%</td></tr>`
      )
      .join("");

    const emotionRows = (r.emotion_breakdown || [])
      .map(
        (e) =>
          `<tr><td>${escapeHtml(e.emotion)}</td><td>${e.count}</td><td>${e.percentage}%</td></tr>`
      )
      .join("");

    const themesHtml = (r.top_themes || []).length
      ? r.top_themes
          .map(
            (t) =>
              `<span class="theme-chip">${escapeHtml(t.theme)} <span class="theme-count">&times;${t.count}</span></span>`
          )
          .join("")
      : `<p class="muted">No themes extracted yet.</p>`;

    const hl = r.highlights || {};
    const renderHighlight = (label, item, cls) => {
      if (!item) return "";
      return `<div class="highlight-box ${cls}">
        <strong>${label} (${escapeHtml(item.entry_date || "Undated")}${item.title ? " — " + escapeHtml(item.title) : ""})</strong>
        <p class="muted">Sentiment: ${escapeHtml(item.sentiment_label)} (${item.sentiment_score >= 0 ? "+" : ""}${item.sentiment_score.toFixed(2)}) &bull; Emotion: ${escapeHtml(item.primary_emotion)}</p>
        <p style="margin:6px 0 0;">"${escapeHtml(item.excerpt)}"</p>
      </div>`;
    };

    const mixedHtml = (hl.mixed_emotion_entries || [])
      .map((m) => renderHighlight("Mixed-Emotion Reflection", m, ""))
      .join("");

    const promptsHtml = (r.reflection_prompts || [])
      .map((p) => `<li>${escapeHtml(p)}</li>`)
      .join("");

    sheet.innerHTML = `
      <header class="report-header">
        <div>
          <h2>Nilay Monthly Assessment — ${escapeHtml(r.month)}</h2>
          <p class="muted">Generated locally on ${escapeHtml(r.generated_at)} &bull; Engine: ${escapeHtml(r.engine_mode || "not audited")}</p>
        </div>
        <div class="pill pill-privacy">Private Local Report</div>
      </header>

      <div class="report-metrics">
        <div class="report-metric-box">
          <span>Audited Entries</span>
          <strong>${r.audited_entries} / ${r.total_entries}</strong>
        </div>
        <div class="report-metric-box">
          <span>Overall Sentiment</span>
          <strong style="text-transform:capitalize;">${escapeHtml(overall.label)} (${overall.avg_score >= 0 ? "+" : ""}${overall.avg_score.toFixed(2)})</strong>
        </div>
        <div class="report-metric-box">
          <span>Monthly Trajectory</span>
          <strong style="text-transform:capitalize;">${escapeHtml(r.trend_direction.replace("_", " "))}</strong>
        </div>
        <div class="report-metric-box">
          <span>Emotional Volatility</span>
          <strong>&sigma; ${overall.volatility_std.toFixed(2)}</strong>
        </div>
      </div>

      <section class="report-section">
        <h3>Sentiment &amp; Emotion Breakdown</h3>
        <div class="two-col-grid">
          <table class="report-table">
            <thead><tr><th>Sentiment</th><th>Entries</th><th>Share</th></tr></thead>
            <tbody>${sentimentRows}</tbody>
          </table>
          <table class="report-table">
            <thead><tr><th>Primary Emotion</th><th>Entries</th><th>Share</th></tr></thead>
            <tbody>${emotionRows || '<tr><td colspan="3" class="muted">No data</td></tr>'}</tbody>
          </table>
        </div>
      </section>

      <section class="report-section">
        <h3>Recurring TagLish Themes</h3>
        <div class="themes-grid">${themesHtml}</div>
      </section>

      <section class="report-section">
        <h3>Emotional Highlights</h3>
        ${renderHighlight("Brightest Moment", hl.brightest_entry, "pos")}
        ${renderHighlight("Most Challenging Moment", hl.most_challenging_entry, "neg")}
        ${mixedHtml}
      </section>

      <section class="report-section">
        <h3>Offline Reflection Prompts</h3>
        <ul class="prompt-list">${promptsHtml}</ul>
      </section>
    `;
  }

  // ------------------------------------------------------------------
  // File Upload & Audit Actions
  // ------------------------------------------------------------------
  async function uploadFiles(fileList) {
    if (!fileList || fileList.length === 0) return;

    const formData = new FormData();
    for (const file of fileList) {
      formData.append("files", file);
    }

    showBanner(`Importing ${fileList.length} file(s)...`, "info");
    try {
      const res = await apiFetch("/api/ingest", {
        method: "POST",
        body: formData,
      });

      const summaryEl = $("ingest-summary");
      summaryEl.classList.remove("hidden");
      const warnHtml = res.warnings.length
        ? `<div class="muted" style="margin-top:6px;">Warnings: ${res.warnings.map(escapeHtml).join(" | ")}</div>`
        : "";
      summaryEl.innerHTML = `
        <strong>Import complete:</strong>
        ${res.entries_inserted} new entries saved,
        ${res.duplicates_skipped} duplicate(s) skipped,
        ${res.undated_count} undated.
        ${warnHtml}
      `;

      const firstMonth = res.months_affected.find((m) => m !== "undated") || null;
      await refreshAll(firstMonth);
      showBanner(
        `Imported ${res.entries_inserted} new journal entries (${res.duplicates_skipped} duplicates skipped). Click "Run Batch Audit" to analyze.`,
        "success"
      );
    } catch (err) {
      showBanner(`Import failed: ${err.message}`, "error");
    }
  }

  async function runAudit(reanalyze = false) {
    const btn = $("run-audit-btn");
    const reBtn = $("reanalyze-btn");
    btn.disabled = true;
    reBtn.disabled = true;
    showBanner("Running offline TagLish NLP batch audit...", "info");

    try {
      const payload = {
        month: state.selectedMonth || null,
        reanalyze,
      };
      const res = await apiFetch("/api/audits/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      await refreshAll();
      showBanner(
        `Audit #${res.audit_run_id} completed (${res.entries_processed} entries in ${res.duration_ms} ms using ${res.engine_mode}).`,
        "success"
      );
    } catch (err) {
      showBanner(`Audit failed: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      reBtn.disabled = false;
    }
  }

  async function refreshAll(preferredMonth = null) {
    await loadHealth();
    await loadMonths(preferredMonth);
    await Promise.all([loadTrends(), loadLastAuditSpeed()]);
    if ($("tab-entries").classList.contains("active")) {
      await loadEntries();
    }
    if ($("tab-report").classList.contains("active")) {
      await loadMonthlyReport();
    }
  }

  // ------------------------------------------------------------------
  // Event Wiring
  // ------------------------------------------------------------------
  function initEvents() {
    const fileInput = $("file-input");
    const dropzone = $("dropzone");

    fileInput.addEventListener("change", (e) => {
      uploadFiles(e.target.files);
      fileInput.value = "";
    });

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });

    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });

    dropzone.addEventListener("drop", (e) => {
      uploadFiles(e.dataTransfer.files);
    });

    $("month-select").addEventListener("change", async (e) => {
      state.selectedMonth = e.target.value;
      hideBanner();
      await loadTrends();
      if ($("tab-entries").classList.contains("active")) await loadEntries();
      if ($("tab-report").classList.contains("active")) await loadMonthlyReport();
    });

    $("quick-write-btn").addEventListener("click", () => switchTab("write"));
    $("entry-date-input").value = getLocalTodayIso();
    $("entry-text-input").addEventListener("input", updateComposerWordCount);
    $("journal-form").addEventListener("submit", submitDirectEntry);
    $("clear-entry-btn").addEventListener("click", () => {
      $("entry-title-input").value = "";
      $("entry-text-input").value = "";
      $("entry-date-input").value = getLocalTodayIso();
      updateComposerWordCount();
    });

    $("run-audit-btn").addEventListener("click", () => runAudit(false));
    $("reanalyze-btn").addEventListener("click", () => runAudit(true));
    $("refresh-report-btn").addEventListener("click", () => loadMonthlyReport());
    $("print-report-btn").addEventListener("click", () => window.print());
  }

  document.addEventListener("DOMContentLoaded", async () => {
    initTabs();
    initEvents();
    try {
      await refreshAll();
    } catch (err) {
      showBanner(`Could not connect to local Nilay backend: ${err.message}`, "error");
    }
  });
})();
