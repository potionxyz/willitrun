// app.js — the user interface. Loads the JSON data, reads the form, calls
// the pure functions in estimate.js and draws the results. No maths lives
// here except formatting.

import {
  estimateVram,
  getVerdict,
  relativeSpeed,
  averagePrice,
  evaluateAll,
  sortRows,
} from "./estimate.js";

const $ = (id) => document.getElementById(id);

const VERDICT_TEXT = { fits: "Fits", tight: "Tight", "wont-fit": "Won't fit" };
const PROVIDER_NAMES = { runpod: "RunPod", vastai: "Vast.ai" };
const CONTEXT_OPTIONS = [2048, 4096, 8192, 16384, 32768, 65536, 131072];

let models = [];
let gpus = [];
let refGpu = null;

// ---------------------------------------------------------------------------
// Start-up
// ---------------------------------------------------------------------------

setUpThemeToggle();
init().catch((err) => {
  const box = $("load-error");
  box.hidden = false;
  box.textContent =
    "Couldn't load the data files. If you opened index.html directly from disk, " +
    "run a local server instead (see README). Details: " + err.message;
});

async function init() {
  const [modelData, gpuData] = await Promise.all([
    fetch("data/models.json").then(checkOk),
    fetch("data/gpus.json").then(checkOk),
  ]);
  models = modelData.models;
  gpus = gpuData.gpus;
  refGpu = gpus.find((g) => g.id === gpuData.reference_gpu);

  fillModelSelect();
  fillGpuSelect();
  restoreFromUrl();
  applyModelDefaults(currentModel(), /* keepUrlValues */ true);

  // Changing the model resets the workload to that model's defaults.
  $("model").addEventListener("change", () => {
    applyModelDefaults(currentModel(), false);
    update();
  });
  $("setup").addEventListener("input", update);
  $("setup").addEventListener("submit", (e) => e.preventDefault());
  $("sort").addEventListener("change", update);
  $("show-all").addEventListener("change", update);
  setUpTracking();

  update();
}

// ---------------------------------------------------------------------------
// Anonymous usage counts (GoatCounter events): which models, precisions and
// GPUs people check, and clicks on feedback links. No personal data, no
// cookies. Only real user actions are counted, not the initial page load.
// ---------------------------------------------------------------------------

const GITHUB = "https://github.com/potionxyz/willitrun";

function track(path) {
  window.goatcounter?.count?.({ path, title: path, event: true });
}

function setUpTracking() {
  $("model").addEventListener("change", () => track(`pick/model/${$("model").value}`));
  $("precision").addEventListener("change", () => track(`pick/precision/${$("model").value}/${$("precision").value}`));
  $("gpu").addEventListener("change", () => track(`pick/gpu/${$("gpu").value}`));
  $("sort").addEventListener("change", () => track(`table/sort/${$("sort").value}`));
  $("show-all").addEventListener("change", () => $("show-all").checked && track("table/show-all"));
  // Any link with data-track="name" (feedback links, FAQ presets).
  document.addEventListener("click", (e) => {
    const el = e.target.closest("[data-track]");
    if (el) track(el.dataset.track);
  });
}

/** Keep the "Report it" link prefilled with the current calculator settings. */
function updateFeedbackLinks() {
  const params = new URLSearchParams({ template: "wrong-estimate.yml", link: location.href });
  $("report-link").href = `${GITHUB}/issues/new?${params}`;
}

function checkOk(response) {
  if (!response.ok) throw new Error(`${response.url}: HTTP ${response.status}`);
  return response.json();
}

// ---------------------------------------------------------------------------
// Form helpers
// ---------------------------------------------------------------------------

function fillModelSelect() {
  const groups = { image: "Image", video: "Video", llm: "LLM" };
  for (const [type, label] of Object.entries(groups)) {
    const group = document.createElement("optgroup");
    group.label = label;
    for (const m of models.filter((m) => m.type === type)) {
      group.append(new Option(m.name, m.id));
    }
    $("model").append(group);
  }
}

function fillGpuSelect() {
  for (const g of gpus) $("gpu").append(new Option(`${g.name}`, g.id));
  $("gpu").value = refGpu.id;
}

function currentModel() {
  return models.find((m) => m.id === $("model").value);
}

function currentGpu() {
  return gpus.find((g) => g.id === $("gpu").value);
}

/** Show the right workload inputs and fill in the model's defaults. */
function applyModelDefaults(model, keepUrlValues) {
  const isLlm = model.type === "llm";
  $("diffusion-settings").hidden = isLlm;
  $("llm-settings").hidden = !isLlm;
  $("frames-label").hidden = model.type !== "video";

  if (isLlm) {
    const select = $("context");
    const previous = Number(select.value);
    select.replaceChildren(
      ...CONTEXT_OPTIONS.filter((n) => n <= model.llm.max_context).map(
        (n) => new Option(n.toLocaleString("en-GB"), n)
      )
    );
    select.value = keepUrlValues && previous ? previous : model.llm.default_context;
    if (!select.value) select.value = model.llm.default_context;
  } else if (!keepUrlValues || !$("width").value) {
    const [w, h] = model.diffusion.default_resolution;
    $("width").value = w;
    $("height").value = h;
    $("frames").value = model.diffusion.default_frames ?? 1;
  }
}

/** Read the form into the settings object that estimate.js expects. */
function readSettings() {
  // Clamp numbers so half-typed input (e.g. "1") doesn't produce nonsense.
  const num = (id, min, max) => Math.min(max, Math.max(min, Number($(id).value) || min));
  return {
    precision: $("precision").value,
    encoderPrecision: $("encoder-precision").value,
    unloadEncoder: $("unload-encoder").checked,
    width: num("width", 64, 8192),
    height: num("height", 64, 8192),
    frames: num("frames", 1, 1000),
    contextLength: Number($("context").value) || 8192,
  };
}

// Keep the current setup in the URL so results can be shared as a link.
const URL_FIELDS = ["model", "precision", "gpu", "width", "height", "frames", "context", "encoder-precision"];

function saveToUrl() {
  const params = new URLSearchParams();
  for (const id of URL_FIELDS) if (!$(id).closest("[hidden]")) params.set(id, $(id).value);
  if ($("unload-encoder").checked) params.set("unload", "1");
  history.replaceState(null, "", `?${params}`);
}

function restoreFromUrl() {
  const params = new URLSearchParams(location.search);
  if (params.has("model")) $("model").value = params.get("model");
  if (!currentModel()) $("model").selectedIndex = 0;
  // The context <select> is filled later, so stash its value for applyModelDefaults.
  if (params.has("context")) $("context").append(new Option("", params.get("context")));
  for (const id of URL_FIELDS) {
    if (id !== "model" && params.has(id)) $(id).value = params.get(id);
  }
  if (!currentGpu()) $("gpu").value = refGpu.id;
  $("unload-encoder").checked = params.get("unload") === "1";
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

const fmtGB = (gb) => `${gb.toFixed(1)} GB`;
const fmtUSD = (usd) => `$${usd.toFixed(2)}`;
const fmtRatio = ([lo, hi]) => `${lo.toFixed(1)}–${hi.toFixed(1)}×`;
const stars = (n) => "●".repeat(n) + "○".repeat(5 - n);

function update() {
  const model = currentModel();
  const gpu = currentGpu();
  const settings = readSettings();

  const estimate = estimateVram(model, settings);
  const verdict = getVerdict(estimate, gpu);
  const speed = relativeSpeed(model, estimate, gpu, refGpu, settings.precision);

  renderVerdict(estimate, verdict, gpu);
  renderBar(estimate, gpu);
  renderBreakdown(estimate);
  renderSpeed(speed, verdict, model);
  renderModelNote(model, estimate);
  renderPrice(gpu);
  renderDataWarning(model, gpu);
  renderTable(model, settings, gpu);
  saveToUrl();
  updateFeedbackLinks();
}

function renderVerdict(estimate, verdict, gpu) {
  const badge = $("verdict");
  badge.className = `verdict ${verdict.status}`;
  badge.textContent = VERDICT_TEXT[verdict.status];

  const free = verdict.headroomGB;
  $("verdict-detail").textContent =
    `Needs about ${fmtGB(estimate.totalGB)} of ${gpu.vram_gb} GB · ` +
    (free >= 0
      ? `${fmtGB(free)} free (${Math.round(verdict.headroomFraction * 100)}%)`
      : `${fmtGB(-free)} short`);

  const note = $("offload-note");
  note.hidden = !verdict.offloadPossible;
  note.textContent =
    "It might still run with CPU offloading (e.g. ComfyUI low-VRAM mode or llama.cpp partial GPU offload), " +
    "keeping part of the weights in system RAM. Expect it to be much slower, and you'll need enough system RAM.";
}

function renderBar(estimate, gpu) {
  // Scale the bar to whichever is bigger, so the capacity line is always visible.
  const scale = Math.max(estimate.totalGB, gpu.vram_gb);
  const bar = $("bar");
  bar.replaceChildren(
    ...estimate.items
      .filter((i) => i.counted)
      .map((i) => {
        const seg = document.createElement("div");
        seg.className = `segment ${i.kind}`;
        seg.style.width = `${(i.gb / scale) * 100}%`;
        seg.title = `${i.label}: ${fmtGB(i.gb)}`;
        return seg;
      })
  );
  bar.setAttribute("aria-label", `${fmtGB(estimate.totalGB)} needed out of ${gpu.vram_gb} GB available`);

  const line = $("bar-capacity");
  line.style.left = `calc(${(gpu.vram_gb / scale) * 100}% - 1.5px)`;
  line.dataset.label = `${gpu.vram_gb} GB available`;
  // Near the right edge, put the label on the left of the line so it isn't cut off.
  line.classList.toggle("edge", gpu.vram_gb / scale > 0.8);
}

function renderBreakdown(estimate) {
  const rows = estimate.items.map((i) => {
    const li = document.createElement("li");
    if (!i.counted) {
      li.classList.add("not-counted");
      li.title = "Unloaded before the peak stage, so not counted";
    }
    const swatch = document.createElement("span");
    swatch.className = `swatch ${i.kind}`;
    const label = document.createElement("span");
    label.textContent = i.counted ? i.label : `${i.label} (unloaded)`;
    const gb = document.createElement("span");
    gb.className = "gb";
    gb.textContent = fmtGB(i.gb);
    li.append(swatch, label, gb);
    return li;
  });
  const total = document.createElement("li");
  total.className = "total";
  total.innerHTML = `<span>Estimated peak</span><span class="gb">${fmtGB(estimate.totalGB)}</span>`;
  $("breakdown").replaceChildren(...rows, total);
}

function renderSpeed(speed, verdict, model) {
  $("speed").innerHTML =
    `<span class="rating" aria-label="${speed.rating} out of 5">${stars(speed.rating)}</span> ` +
    `≈ ${fmtRatio(speed.ratioRange)} an ${refGpu.name}`;

  let detail = `Based on ${speed.basis}.`;
  if (speed.tokensPerSecond) {
    const [lo, hi] = speed.tokensPerSecond;
    detail += ` Roughly ${Math.round(lo)}–${Math.round(hi)} tokens/s when generating (single user).`;
  }
  if (speed.fp8) {
    detail += speed.fp8.supported
      ? ` If your software uses FP8 maths (e.g. ComfyUI's --fast option): ≈ ${fmtRatio(speed.fp8.ratioRange)} an ${refGpu.name} also using FP8.`
      : ` This card has no FP8 tensor cores, so against an ${refGpu.name} using FP8 maths (e.g. ComfyUI's --fast) it's ≈ ${fmtRatio(speed.fp8.ratioRange)}.`;
  } else if (model.type !== "llm") {
    detail += " Pick FP8 precision to see the speed with FP8 maths on newer cards.";
  }
  if (verdict.status === "wont-fit") detail += " If it only runs with offloading, it will be far slower than this.";
  $("speed-detail").textContent = detail;
}

function renderModelNote(model, estimate) {
  const box = $("model-note");
  box.hidden = !model.ram_note;
  if (!model.ram_note) return;
  const weights = estimate.items.find((i) => i.kind === "weights")?.gb ?? 0;
  box.textContent = model.ram_note.replace("{weights}", fmtGB(weights));
}

/** Short source label for the table, e.g. "RunPod + Vast.ai" or "Vast.ai". */
function priceSources(gpu) {
  return Object.entries(gpu.prices ?? {})
    .filter(([, p]) => p.usd_per_hour !== null)
    .map(([k]) => PROVIDER_NAMES[k] ?? k)
    .join(" + ");
}

function renderPrice(gpu) {
  const avg = averagePrice(gpu);
  const entries = Object.entries(gpu.prices ?? {});
  if (avg === null) {
    $("price").textContent = "Not commonly rented";
    $("price-detail").textContent = "Consumer card: no listing found on RunPod or Vast.ai.";
    return;
  }
  $("price").textContent = `≈ ${fmtUSD(avg)} / hour (average)`;
  const parts = entries.map(([provider, p]) => {
    const name = PROVIDER_NAMES[provider] ?? provider;
    if (p.usd_per_hour === null) return `${name}: not listed`;
    const flag = p.verified ? "" : " (estimate, unverified)";
    const detail = [p.tier, p.basis].filter(Boolean).join(", ");
    return `${name}: ${fmtUSD(p.usd_per_hour)}${detail ? ` (${detail})` : ""}${flag}`;
  });
  const checked = entries.map(([, p]) => p.checked).sort().at(0);
  $("price-detail").textContent = `${parts.join(" · ")}. Last checked ${checked}. Prices change often.`;
}

function renderDataWarning(model, gpu) {
  const unverified = [model, gpu].filter((x) => !x.verified).map((x) => x.name);
  const box = $("data-warning");
  box.hidden = unverified.length === 0;
  box.textContent = `⚠ Some numbers for ${unverified.join(" and ")} haven't been verified against a primary source yet. See data/*.json for details.`;
}

function renderTable(model, settings, selectedGpu) {
  const showAll = $("show-all").checked;
  let rows = evaluateAll(model, settings, gpus, refGpu);
  if (!showAll) rows = rows.filter((r) => r.verdict.status !== "wont-fit");
  rows = sortRows(rows, $("sort").value);

  const tbody = $("compare").querySelector("tbody");
  if (rows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="6" class="muted">No GPU in the list can hold this fully. Tick the box above to see the closest ones.</td></tr>`;
    return;
  }
  tbody.replaceChildren(
    ...rows.map(({ gpu, verdict, speed, pricePerHour }) => {
      const tr = document.createElement("tr");
      tr.className = "clickable" + (gpu.id === selectedGpu.id ? " selected" : "");
      const select = () => {
        $("gpu").value = gpu.id;
        update();
        $("result-heading").scrollIntoView({ behavior: "smooth", block: "center" });
      };
      // Rows are clickable, so make them reachable and usable by keyboard too.
      tr.tabIndex = 0;
      tr.setAttribute("aria-label", `Select ${gpu.name}`);
      if (gpu.id === selectedGpu.id) tr.setAttribute("aria-current", "true");
      tr.addEventListener("click", select);
      tr.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          select();
        }
      });
      const cells = [
        gpu.name,
        `${gpu.vram_gb} GB`,
        verdict.headroomGB >= 0 ? `+${fmtGB(verdict.headroomGB)}` : `−${fmtGB(-verdict.headroomGB)}`,
        null, // verdict pill, filled below
        `${stars(speed.rating)} ${fmtRatio(speed.ratioRange)}`,
        pricePerHour === null ? "—" : `${fmtUSD(pricePerHour)} · ${priceSources(gpu)}`,
      ];
      cells.forEach((text, i) => {
        const td = document.createElement("td");
        if (i === 3) {
          td.innerHTML = `<span class="pill ${verdict.status}">${VERDICT_TEXT[verdict.status]}</span>`;
        } else {
          td.textContent = text;
          if (i > 0) td.className = "num";
        }
        tr.append(td);
      });
      return tr;
    })
  );
}

// ---------------------------------------------------------------------------
// Dark mode toggle: follows the OS by default; the button overrides it and
// the choice is remembered in localStorage.
// ---------------------------------------------------------------------------

function setUpThemeToggle() {
  const saved = localStorage.getItem("theme");
  if (saved) document.documentElement.dataset.theme = saved;
  $("theme-toggle").addEventListener("click", () => {
    const current =
      document.documentElement.dataset.theme ??
      (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("theme", next);
  });
}
