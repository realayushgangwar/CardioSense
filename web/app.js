/* ==========================================================================
   CardioSense Frontend Controller (Vanilla JS + Tailwind CDN + Chart.js)
   ========================================================================== */

const SAMPLE_PRESETS = {
  low: {
    age: 28, male: 0, education: 3, currentSmoker: 0, cigsPerDay: 0,
    sysBP: 112, diaBP: 72, totChol: 175, BMI: 22.0, heartRate: 68, glucose: 82,
    prevalentHyp: 0, BPMeds: 0, diabetes: 0, prevalentStroke: 0,
  },
  moderate: {
    age: 40, male: 0, education: 2, currentSmoker: 0, cigsPerDay: 0,
    sysBP: 132, diaBP: 84, totChol: 220, BMI: 26.2, heartRate: 74, glucose: 94,
    prevalentHyp: 0, BPMeds: 0, diabetes: 0, prevalentStroke: 0,
  },
  high: {
    age: 65, male: 1, education: 1, currentSmoker: 1, cigsPerDay: 30,
    sysBP: 165, diaBP: 98, totChol: 270, BMI: 30.5, heartRate: 80, glucose: 180,
    prevalentHyp: 1, BPMeds: 1, diabetes: 1, prevalentStroke: 0,
  },
};

const RISK_META = {
  Low: {
    color: "#5FB88A",
    bg: "rgba(95, 184, 138, 0.14)",
    badge: "LOW RISK",
    icon: "shield-check",
    sentence: "indicates a low estimated 10-year CHD probability. Continue healthy lifestyle habits and routine preventive checkups.",
  },
  Moderate: {
    color: "#E8B563",
    bg: "rgba(232, 181, 99, 0.16)",
    badge: "MODERATE RISK",
    icon: "alert-triangle",
    sentence: "places this profile in the moderate 10-year CHD risk tier. Addressing elevated modifiable factors early can reduce long-term risk.",
  },
  High: {
    color: "#E27D7D",
    bg: "rgba(226, 125, 125, 0.16)",
    badge: "HIGH RISK",
    icon: "alert-octagon",
    sentence: "places this profile in the high 10-year CHD risk tier. A proactive clinical review of blood pressure, lipids, glucose, or smoking is advised.",
  },
};

const SEVERITY_ORDER = { High: 3, Elevated: 2, Borderline: 1 };

let featureSpecs = [];
let formValues = {};
let debounceTimer = null;
let shapChart = null;
let perfBarChart = null;
let featImpChart = null;

/* ── Theme Toggle (remembered in localStorage) ──────────────────────────── */
function initTheme() {
  const saved = localStorage.getItem("cardiosense_theme");
  const isDark = saved === "dark";
  document.documentElement.classList.toggle("dark", isDark);
  updateThemeButton(isDark);

  document.getElementById("theme-toggle").addEventListener("click", () => {
    const nextDark = !document.documentElement.classList.contains("dark");
    document.documentElement.classList.toggle("dark", nextDark);
    localStorage.setItem("cardiosense_theme", nextDark ? "dark" : "light");
    updateThemeButton(nextDark);
    refreshChartColors();
  });
}

function updateThemeButton(isDark) {
  const label = document.getElementById("theme-label");
  const icon = document.getElementById("theme-icon");
  label.textContent = isDark ? "Light" : "Dark";
  icon.setAttribute("data-lucide", isDark ? "sun" : "moon");
  lucide.createIcons();
}

/* ── Mobile Navigation & Scroll Reveal ──────────────────────────────────── */
function initNavigationAndReveal() {
  const menuBtn = document.getElementById("mobile-menu-btn");
  const menu = document.getElementById("mobile-menu");

  menuBtn.addEventListener("click", () => {
    const isHidden = menu.classList.toggle("hidden");
    menuBtn.setAttribute("aria-expanded", String(!isHidden));
  });

  document.querySelectorAll(".mobile-nav-link").forEach((link) => {
    link.addEventListener("click", () => {
      menu.classList.add("hidden");
      menuBtn.setAttribute("aria-expanded", "false");
    });
  });

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          observer.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.1 }
  );
  document.querySelectorAll(".reveal").forEach((el) => observer.observe(el));
}

/* ── API Helper ─────────────────────────────────────────────────────────── */
async function fetchJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    if (data?.details && Array.isArray(data.details)) {
      throw new Error(data.details.map((d) => d.message).join(" | "));
    }
    throw new Error(data?.detail || data?.error || `HTTP ${res.status}`);
  }
  return data;
}

/* ── Build Dynamic Form from /api/features ──────────────────────────────── */
async function loadFeatures() {
  try {
    const res = await fetchJson("/api/features");
    featureSpecs = res.features || [];
    featureSpecs.forEach((f) => {
      formValues[f.name] = f.default;
    });
    renderFormFields();
    document.getElementById("form-loading").classList.add("hidden");
    document.getElementById("dynamic-fields").classList.remove("hidden");
    const submitBtn = document.getElementById("predict-submit-btn");
    submitBtn.classList.remove("hidden");
    submitBtn.classList.add("inline-flex");
  } catch (err) {
    document.getElementById("server-alert").classList.remove("hidden");
    document.getElementById("form-loading").textContent = "Failed to load form schema.";
  }
}

function renderFormFields() {
  const container = document.getElementById("dynamic-fields");
  container.innerHTML = "";
  const sections = ["Demographics", "Lifestyle", "Clinical"];

  sections.forEach((section) => {
    const items = featureSpecs.filter((f) => f.section === section);
    if (!items.length) return;

    const group = document.createElement("div");
    group.className = "space-y-3.5";
    group.innerHTML = `<h3 class="border-b pb-1.5 text-xs font-bold uppercase tracking-wider" style="border-color: var(--border); color: var(--accent-strong);">${section}</h3>`;

    items.forEach((f) => {
      const wrap = document.createElement("div");
      wrap.className = "space-y-1.5";
      const val = formValues[f.name];

      const tooltipHtml = `
        <span class="cs-tooltip-wrap relative inline-flex items-center">
          <button type="button" aria-label="Info about ${f.label}" class="p-0.5 opacity-65 hover:opacity-100 focus:outline-none">
            <i data-lucide="help-circle" class="h-3.5 w-3.5"></i>
          </button>
          <span class="cs-tooltip cs-card absolute right-0 top-5 z-30 w-56 p-2.5 text-[11px] leading-relaxed">${f.description}</span>
        </span>
      `;

      if (f.type === "boolean") {
        const checked = Number(val) === 1;
        wrap.innerHTML = `
          <div class="cs-soft-box flex items-center justify-between px-3.5 py-2.5">
            <div class="flex items-center gap-1.5">
              <label for="input-${f.name}" class="text-xs font-medium">${f.label}</label>
              ${tooltipHtml}
            </div>
            <button
              id="input-${f.name}"
              type="button"
              role="switch"
              aria-checked="${checked}"
              data-field="${f.name}"
              class="cs-toggle"
            ><span class="cs-toggle-thumb"></span></button>
          </div>
        `;
      } else if (f.type === "select" && f.options) {
        const opts = f.options
          .map((o) => `<option value="${o.value}" ${Number(val) === Number(o.value) ? "selected" : ""}>${o.label}</option>`)
          .join("");
        wrap.innerHTML = `
          <div class="flex items-center justify-between">
            <label for="input-${f.name}" class="text-xs font-medium">${f.label}</label>
            ${tooltipHtml}
          </div>
          <select id="input-${f.name}" data-field="${f.name}" class="cs-soft-box w-full px-3 py-2 text-sm focus:outline-none">
            ${opts}
          </select>
        `;
      } else {
        const pct = Math.max(0, Math.min(100, ((Number(val) - f.min) / (f.max - f.min || 1)) * 100));
        wrap.innerHTML = `
          <div class="flex items-center justify-between gap-2">
            <label for="input-${f.name}" class="text-xs font-medium">${f.label} <span class="text-[11px] opacity-65">(${f.unit})</span></label>
            ${tooltipHtml}
          </div>
          <div class="flex items-center gap-3">
            <input
              id="slider-${f.name}"
              type="range"
              min="${f.min}" max="${f.max}" step="${f.step}" value="${val}"
              data-field="${f.name}"
              aria-label="${f.label} slider"
              style="--slider-pct: ${pct.toFixed(1)}%;"
              class="cs-slider h-1.5 flex-1 cursor-pointer rounded-lg"
            />
            <input
              id="input-${f.name}"
              type="number"
              min="${f.min}" max="${f.max}" step="${f.step}" value="${val}"
              data-field="${f.name}"
              class="cs-soft-box w-24 px-2.5 py-1.5 text-right text-sm focus:outline-none"
            />
          </div>
          <p id="err-${f.name}" class="hidden text-[11px] font-medium" style="color: var(--risk-high);"></p>
        `;
      }

      group.appendChild(wrap);
    });

    container.appendChild(group);
  });

  bindFormEvents();
  lucide.createIcons();
}

function bindFormEvents() {
  document.querySelectorAll("[data-field]").forEach((el) => {
    const field = el.dataset.field;
    if (el.getAttribute("role") === "switch") {
      el.addEventListener("click", () => {
        const next = el.getAttribute("aria-checked") === "true" ? 0 : 1;
        formValues[field] = next;
        el.setAttribute("aria-checked", String(next === 1));
        validateAndSchedulePredict();
      });
    } else {
      el.addEventListener("input", (e) => {
        formValues[field] = e.target.value;
        // Sync paired slider <-> number box and slider fill track
        const slider = document.getElementById(`slider-${field}`);
        const numBox = document.getElementById(`input-${field}`);
        if (slider && e.target !== slider) slider.value = e.target.value;
        if (numBox && e.target !== numBox) numBox.value = e.target.value;
        if (slider) {
          const min = Number(slider.min);
          const max = Number(slider.max);
          const pct = Math.max(0, Math.min(100, ((Number(e.target.value) - min) / (max - min || 1)) * 100));
          slider.style.setProperty("--slider-pct", `${pct.toFixed(1)}%`);
        }
        validateAndSchedulePredict();
      });
    }
  });
}

function validateInputs() {
  let valid = true;
  featureSpecs.forEach((f) => {
    const errEl = document.getElementById(`err-${f.name}`);
    if (!errEl) return;
    errEl.classList.add("hidden");
    errEl.textContent = "";

    const raw = formValues[f.name];
    const num = Number(raw);
    if (raw === "" || Number.isNaN(num)) {
      errEl.textContent = "Please enter a valid number.";
      errEl.classList.remove("hidden");
      valid = false;
    } else if (num < f.min || num > f.max) {
      errEl.textContent = `Must be between ${f.min} and ${f.max}.`;
      errEl.classList.remove("hidden");
      valid = false;
    }
  });

  const sys = Number(formValues.sysBP);
  const dia = Number(formValues.diaBP);
  if (!Number.isNaN(sys) && !Number.isNaN(dia) && dia >= sys) {
    const errDia = document.getElementById("err-diaBP");
    if (errDia) {
      errDia.textContent = `Diastolic BP (${dia}) must be below Systolic BP (${sys}).`;
      errDia.classList.remove("hidden");
    }
    valid = false;
  }

  if (Number(formValues.currentSmoker) === 0 && Number(formValues.cigsPerDay) > 0) {
    const errCigs = document.getElementById("err-cigsPerDay");
    if (errCigs) {
      errCigs.textContent = "Set to 0 for non-smokers or toggle Current Smoker on.";
      errCigs.classList.remove("hidden");
    }
    valid = false;
  }

  document.getElementById("predict-submit-btn").disabled = !valid;
  return valid;
}

function validateAndSchedulePredict() {
  clearTimeout(debounceTimer);
  if (!validateInputs()) return;
  debounceTimer = setTimeout(() => runPrediction(), 350);
}

/* ── Prediction & Live Results ──────────────────────────────────────────── */
async function runPrediction() {
  if (!validateInputs()) return;

  showResultState("loading");
  try {
    const payload = {};
    featureSpecs.forEach((f) => {
      const v = formValues[f.name];
      payload[f.name] =
        f.type === "integer" || f.type === "boolean" || (f.type === "select" && f.name === "male")
          ? parseInt(v, 10)
          : parseFloat(v);
    });

    const data = await fetchJson("/api/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    });

    renderPredictionResults(data);
    showResultState("content");
  } catch (err) {
    document.getElementById("results-error-msg").textContent = err.message;
    showResultState("error");
  }
}

function showResultState(state) {
  ["empty", "loading", "error", "content"].forEach((s) => {
    document.getElementById(`results-${s}`).classList.toggle("hidden", s !== state);
  });
}

function animateCountUp(el, targetPct) {
  const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (prefersReduced) {
    el.textContent = `${targetPct.toFixed(1)}%`;
    return;
  }
  const start = performance.now();
  const duration = 550;
  function step(now) {
    const t = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    el.textContent = `${(targetPct * eased).toFixed(1)}%`;
    if (t < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

function renderPredictionResults(data) {
  const meta = RISK_META[data.risk_level] || RISK_META.Moderate;
  const pct = data.probability * 100;

  // Badge & summary
  const badge = document.getElementById("risk-badge");
  badge.style.backgroundColor = meta.bg;
  badge.style.color = meta.color;
  badge.style.border = `1px solid ${meta.color}`;
  document.getElementById("risk-badge-text").textContent = meta.badge;
  document.getElementById("risk-badge-icon").setAttribute("data-lucide", meta.icon);

  document.getElementById("risk-sentence").textContent =
    `An estimated 10-year probability of ${pct.toFixed(1)}% ${meta.sentence}`;
  document.getElementById("results-meta-note").textContent =
    `Screening cutoff: ${(data.threshold * 100).toFixed(0)}% · Cutoffs: Low <10%, Moderate 10–25%, High >25%`;

  // Animated percentage & gauge sweep (arc length = 263.89)
  animateCountUp(document.getElementById("risk-pct-text"), pct);
  animateCountUp(document.getElementById("gauge-value"), pct);
  document.getElementById("gauge-tier").textContent = `${data.risk_level} Risk`;

  const arc = document.getElementById("gauge-arc");
  arc.style.stroke = meta.color;
  arc.style.strokeDashoffset = String(263.89 * (1 - Math.max(0, Math.min(1, data.probability))));

  // Diverging SHAP Bar Chart
  renderShapChart(data.shap_contributions || []);

  // Recommendations sorted by severity
  renderRecommendations(data.recommendations || []);
  lucide.createIcons();
}

function getChartPalette() {
  const cs = getComputedStyle(document.documentElement);
  return {
    text: cs.getPropertyValue("--text").trim(),
    muted: cs.getPropertyValue("--text-muted").trim(),
    border: cs.getPropertyValue("--border").trim(),
    accent: cs.getPropertyValue("--accent").trim(),
    sky: cs.getPropertyValue("--accent-sky").trim(),
    coral: "#E27D7D",
    sage: "#5FB88A",
  };
}

function renderShapChart(items) {
  const pal = getChartPalette();
  const ctx = document.getElementById("shap-chart").getContext("2d");
  if (shapChart) shapChart.destroy();

  const labels = items.map((i) => i.label.replace(/\s*\([^)]*\)/g, ""));
  const values = items.map((i) => i.shap);
  const colors = values.map((v) => (v >= 0 ? pal.coral : pal.sage));

  shapChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "SHAP (log-odds)",
          data: values,
          backgroundColor: colors,
          borderRadius: 6,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 600 },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (c) => {
              const item = items[c.dataIndex];
              const sign = item.shap >= 0 ? "+" : "";
              return `${sign}${item.shap.toFixed(4)} log-odds (${item.direction}; value: ${item.value ?? "N/A"})`;
            },
          },
        },
      },
      scales: {
        x: {
          grid: { color: pal.border },
          ticks: { color: pal.muted, font: { size: 11 } },
        },
        y: {
          grid: { display: false },
          ticks: { color: pal.text, font: { size: 11 } },
        },
      },
    },
  });
}

function categoryIconName(cat) {
  if (cat.includes("Smoking")) return "cigarette";
  if (cat.includes("Blood Pressure")) return "heart-pulse";
  if (cat.includes("Lipid")) return "droplets";
  if (cat.includes("Weight")) return "scale";
  return "flame";
}

function renderRecommendations(recs) {
  const container = document.getElementById("recommendations-list");
  container.innerHTML = "";

  if (!recs.length) {
    container.innerHTML = `
      <div class="cs-soft-box sm:col-span-2 flex items-start gap-3 p-4" style="border-color: var(--risk-low); background: var(--risk-low-bg);">
        <i data-lucide="check-circle-2" class="h-5 w-5 shrink-0 mt-0.5" style="color: var(--risk-low);"></i>
        <div>
          <p class="text-sm font-bold">Keep it up — no elevated modifiable factors</p>
          <p class="mt-1 text-xs opacity-90">Smoking, blood pressure, cholesterol, BMI, and glucose are all within healthy guideline targets.</p>
        </div>
      </div>
    `;
    return;
  }

  const sorted = [...recs].sort(
    (a, b) => (SEVERITY_ORDER[b.severity] || 0) - (SEVERITY_ORDER[a.severity] || 0)
  );

  sorted.forEach((rec, idx) => {
    const isHigh = rec.severity === "High";
    const sevColor = isHigh ? "var(--risk-high)" : "var(--risk-mod)";
    const sevBg = isHigh ? "var(--risk-high-bg)" : "var(--risk-mod-bg)";

    const card = document.createElement("div");
    card.className = "cs-soft-box rec-stagger p-4";
    card.style.animationDelay = `${idx * 75}ms`;
    card.innerHTML = `
      <div class="flex items-start justify-between gap-2">
        <div class="flex items-center gap-2">
          <span class="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl" style="background: color-mix(in srgb, var(--accent) 16%, transparent); color: var(--accent-strong);">
            <i data-lucide="${categoryIconName(rec.category)}" class="h-4 w-4"></i>
          </span>
          <h4 class="font-heading text-sm font-bold">${rec.category}</h4>
        </div>
        <span class="rounded-full px-2.5 py-0.5 text-[11px] font-bold" style="background: ${sevBg}; color: ${sevColor};">${rec.severity}</span>
      </div>
      <p class="mt-2 text-xs font-semibold" style="color: var(--accent-strong);">${rec.title}</p>
      <p class="mt-1.5 text-xs leading-relaxed" style="color: var(--text-muted);">${rec.advice}</p>
    `;
    container.appendChild(card);
  });
}

/* ── Model Performance Section (/api/metrics) ───────────────────────────── */
async function loadMetrics() {
  try {
    const data = await fetchJson("/api/metrics");

    // Headline stats on Home
    if (data.dataset) {
      document.getElementById("stat-rows").textContent = `${data.dataset.rows.toLocaleString()} patients`;
      document.getElementById("stat-features").textContent = `${data.dataset.features} features`;
    }
    if (data.test_metrics) {
      document.getElementById("stat-roc").textContent = Number(data.test_metrics.roc_auc).toFixed(4);
      document.getElementById("stat-recall").textContent =
        `${(Number(data.test_metrics.recall) * 100).toFixed(1)}% CHD recall at t = ${data.chosen_threshold}`;
    }

    document.getElementById("perf-threshold").textContent = Number(data.chosen_threshold).toFixed(2);
    renderComparisonTable(data.model_comparison || [], data.best_model);
    renderConfusionHeatmap(data.confusion_matrix);
    renderPerfBarChart(data.model_comparison || []);
    renderFeatureImpChart(data.feature_importance || []);
  } catch (err) {
    document.getElementById("server-alert").classList.remove("hidden");
  }
}

function renderComparisonTable(rows, bestModel) {
  const tbody = document.getElementById("comparison-tbody");
  tbody.innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td class="px-5 py-3 font-semibold">
          ${r.Model}
          ${r.Model === bestModel ? `<span class="ml-1.5 rounded-full px-2 py-0.5 text-[10px] font-bold" style="background: color-mix(in srgb, var(--accent) 18%, transparent); color: var(--accent-strong);">Selected</span>` : ""}
        </td>
        <td class="px-3.5 py-3">${Number(r["CV ROC-AUC"]).toFixed(4)}</td>
        <td class="px-3.5 py-3">${Number(r["Test ROC-AUC"]).toFixed(4)}</td>
        <td class="px-3.5 py-3">${Number(r["Test PR-AUC"]).toFixed(4)}</td>
        <td class="px-3.5 py-3">${Number(r.Recall).toFixed(4)}</td>
        <td class="px-3.5 py-3">${Number(r.Precision).toFixed(4)}</td>
        <td class="px-3.5 py-3">${Number(r["F1-Score"]).toFixed(4)}</td>
      </tr>`
    )
    .join("");
}

function renderConfusionHeatmap(cm) {
  if (!cm) return;
  const total = cm.tn + cm.fp + cm.fn + cm.tp || 1;
  const maxVal = Math.max(cm.tn, cm.fp, cm.fn, cm.tp, 1);

  const cells = [
    { label: "True Negative (TN)", sub: "Actual 0 · Pred 0", val: cm.tn, rgb: "79, 179, 169" },
    { label: "False Positive (FP)", sub: "Actual 0 · Pred 1", val: cm.fp, rgb: "232, 181, 99" },
    { label: "False Negative (FN)", sub: "Actual 1 · Pred 0", val: cm.fn, rgb: "226, 125, 125" },
    { label: "True Positive (TP)", sub: "Actual 1 · Pred 1", val: cm.tp, rgb: "95, 184, 138" },
  ];

  document.getElementById("cm-heatmap").innerHTML = cells
    .map((c) => {
      const alpha = (0.14 + 0.34 * (c.val / maxVal)).toFixed(2);
      return `
        <div class="rounded-2xl border p-4" style="border-color: var(--border); background-color: rgba(${c.rgb}, ${alpha});">
          <p class="text-xs font-semibold">${c.label}</p>
          <p class="font-heading mt-1 text-3xl font-extrabold">${c.val}</p>
          <p class="mt-1 text-[11px] opacity-80">${((c.val / total) * 100).toFixed(1)}% · ${c.sub}</p>
        </div>
      `;
    })
    .join("");
}

function renderPerfBarChart(rows) {
  const pal = getChartPalette();
  const ctx = document.getElementById("perf-bar-chart").getContext("2d");
  if (perfBarChart) perfBarChart.destroy();

  perfBarChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: rows.map((r) => r.Model),
      datasets: [
        { label: "CV ROC-AUC", data: rows.map((r) => r["CV ROC-AUC"]), backgroundColor: pal.accent, borderRadius: 6 },
        { label: "Test ROC-AUC", data: rows.map((r) => r["Test ROC-AUC"]), backgroundColor: pal.sky, borderRadius: 6 },
        { label: "Recall", data: rows.map((r) => r.Recall), backgroundColor: "#5FB88A", borderRadius: 6 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { min: 0, max: 1, grid: { color: pal.border }, ticks: { color: pal.muted } },
        x: { grid: { display: false }, ticks: { color: pal.text } },
      },
      plugins: { legend: { labels: { color: pal.text, font: { size: 11 } } } },
    },
  });
}

function renderFeatureImpChart(items) {
  const pal = getChartPalette();
  const ctx = document.getElementById("feature-imp-chart").getContext("2d");
  if (featImpChart) featImpChart.destroy();

  featImpChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: items.map((i) => i.label.replace(/\s*\([^)]*\)/g, "")),
      datasets: [
        {
          label: "Mean |SHAP|",
          data: items.map((i) => i.mean_abs_shap),
          backgroundColor: pal.accent,
          borderRadius: 6,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: pal.border }, ticks: { color: pal.muted } },
        y: { grid: { display: false }, ticks: { color: pal.text, font: { size: 11 } } },
      },
    },
  });
}

function refreshChartColors() {
  [shapChart, perfBarChart, featImpChart].forEach((chart) => {
    if (!chart) return;
    const pal = getChartPalette();
    if (chart.options.scales?.x?.ticks) chart.options.scales.x.ticks.color = pal.muted;
    if (chart.options.scales?.y?.ticks) chart.options.scales.y.ticks.color = pal.text;
    if (chart.options.scales?.x?.grid) chart.options.scales.x.grid.color = pal.border;
    chart.update();
  });
}

/* ── Presets, Reset, Submit & Print ─────────────────────────────────────── */
function initFormActions() {
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = SAMPLE_PRESETS[btn.dataset.preset];
      if (!preset) return;
      Object.assign(formValues, preset);
      renderFormFields();
      validateAndSchedulePredict();
    });
  });

  document.getElementById("reset-btn").addEventListener("click", () => {
    featureSpecs.forEach((f) => {
      formValues[f.name] = f.default;
    });
    renderFormFields();
    validateInputs();
    showResultState("empty");
  });

  document.getElementById("assess-form-panel").addEventListener("submit", (e) => {
    e.preventDefault();
    clearTimeout(debounceTimer);
    runPrediction();
  });

  document.getElementById("download-summary-btn").addEventListener("click", () => {
    window.print();
  });
}

/* ── Boot ───────────────────────────────────────────────────────────────── */
document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initNavigationAndReveal();
  initFormActions();
  loadFeatures();
  loadMetrics();
  lucide.createIcons();
});

