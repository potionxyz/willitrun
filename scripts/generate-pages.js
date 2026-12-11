// generate-pages.js — builds static, search-engine-friendly pages from the data.
//
// Usage:  node scripts/generate-pages.js [outDir]      (default: _site)
//
// It copies the calculator into outDir and adds:
//   /models/                      list of models
//   /models/<model>/              "<model> VRAM requirements"
//   /gpus/                        list of GPUs
//   /gpus/<gpu>/                  "What AI models can the <gpu> run?"
//   /can-i-run/<model>/<gpu>/     "Can I run <model> on <gpu>?"
//   /best-for/                    VRAM sizes
//   /best-for/<N>gb/              "Which AI models run on <N> GB of VRAM?"
//   /sitemap.xml
//
// Why: people search for exact questions like "can I run Wan 2.1 on an RTX
// 3060". A page whose text answers that question can rank for it; a
// calculator that only fills itself in with JavaScript mostly can't.
//
// Every number comes from src/estimate.js, the same code the calculator uses.
// GitHub Actions runs this on every push (.github/workflows/deploy.yml), so
// the pages never go out of date with the data.

import { readFileSync, writeFileSync, mkdirSync, rmSync, cpSync, existsSync } from "node:fs";
import { join, dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  estimateVram,
  getVerdict,
  relativeSpeed,
  averagePrice,
  PRECISION_LABELS,
} from "../src/estimate.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const OUT = resolve(ROOT, process.argv[2] ?? "_site");
const BASE_URL = "https://potionxyz.github.io/willitrun";
const FONTS_URL = "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Space+Grotesk:wght@400;500&display=swap";

// Precisions from largest to smallest, so the first one that fits is the
// best quality that fits. (Q8 is slightly bigger than FP8 because of its
// per-block scales.)
const PRECISIONS = ["fp16", "q8", "fp8", "q4"];
const VERDICT_TEXT = { fits: "Fits", tight: "Tight", "wont-fit": "Won't fit" };
const PROVIDER_NAMES = { runpod: "RunPod", vastai: "Vast.ai" };
const TYPE_LABELS = { image: "Image", video: "Video", llm: "LLM" };

const { models } = readJson("data/models.json");
const { gpus, reference_gpu } = readJson("data/gpus.json");
const refGpu = gpus.find((g) => g.id === reference_gpu);
// Sitemap dates come from the data's own "checked" dates, not the build date,
// so search engines only see a page as changed when its numbers changed.
const maxDate = (...dates) => dates.filter(Boolean).sort().at(-1);
const gpuChecked = (g) => maxDate(g.checked, ...Object.values(g.prices ?? {}).map((p) => p?.checked));
const dataChecked = maxDate(...models.map((m) => m.checked), ...gpus.map(gpuChecked));

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

function readJson(path) {
  return JSON.parse(readFileSync(join(ROOT, path), "utf8"));
}

/** Escape text for safe use inside HTML. */
function esc(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

const gb = (n) => `${n.toFixed(1)} GB`;
const usd = (n) => `$${n.toFixed(2)}`;

/** "an RTX 4070" vs "a GeForce…": pick the article from how the name is said aloud. */
function withArticle(name) {
  // Letters whose spoken name starts with a vowel sound: A, E, F, H, I, L, M, N, O, R, S, X.
  return /^[AEFHILMNORSX]/i.test(name) ? `an ${name}` : `a ${name}`;
}

/** The settings each generated page assumes for a model. */
function defaultSettings(model, precision) {
  const d = model.diffusion;
  return {
    precision,
    // Text encoders: their usual precision at FP16, otherwise the same
    // precision as the model (people pairing a Q4 model with a Q4/FP8 text
    // encoder is the norm; an FP16 T5 next to a Q4 model is not).
    encoderPrecision: encoderPrecisionFor(precision),
    // ComfyUI frees the text encoder before denoising when VRAM is short, so
    // the pages assume it is unloaded. The calculator link keeps this setting.
    unloadEncoder: true,
    width: d?.default_resolution[0],
    height: d?.default_resolution[1],
    frames: d?.default_frames ?? 1,
    contextLength: model.llm?.default_context,
  };
}

function encoderPrecisionFor(precision) {
  return precision === "fp16" ? "default" : precision;
}

/** Human description of the assumed workload, e.g. "832×480, 81 frames". */
function workloadText(model) {
  if (model.type === "llm") return `${model.llm.default_context.toLocaleString("en-GB")} tokens of context`;
  const [w, h] = model.diffusion.default_resolution;
  return model.type === "video" ? `${w}×${h}, ${model.diffusion.default_frames} frames` : `${w}×${h}`;
}

/** Link into the calculator with this exact setup pre-filled. */
function calculatorLink(rel, model, gpu, precision) {
  const s = defaultSettings(model, precision);
  const params = new URLSearchParams({ model: model.id, precision, gpu: gpu.id });
  if (model.type === "llm") {
    params.set("context", s.contextLength);
  } else {
    params.set("width", s.width);
    params.set("height", s.height);
    if (model.type === "video") params.set("frames", s.frames);
    params.set("encoder-precision", s.encoderPrecision);
    params.set("unload", "1");
  }
  return `${rel}?${esc(params.toString())}`;
}

/** Evaluate one model on one GPU at every precision. */
function evaluate(model, gpu) {
  return PRECISIONS.map((precision) => {
    const estimate = estimateVram(model, defaultSettings(model, precision));
    return { precision, estimate, verdict: getVerdict(estimate, gpu) };
  });
}

/** The best (largest) precision that fits, or null. Prefers "fits" over "tight". */
function bestFit(results) {
  return (
    results.find((r) => r.verdict.status === "fits") ??
    results.find((r) => r.verdict.status === "tight") ??
    null
  );
}

/** The model's ram_note (if any) as a notice, with weight sizes filled in. */
function ramNoteHtml(model, precisions) {
  if (!model.ram_note) return "";
  const sizes = precisions
    .map((p) => `${gb(estimateVram(model, defaultSettings(model, p)).items.find((i) => i.kind === "weights").gb)} at ${PRECISION_LABELS[p]}`)
    .join(", ");
  return `<p class="notice">${esc(model.ram_note.replace("{weights}", sizes))}</p>`;
}

const pill = (status) => `<span class="pill ${status}">${VERDICT_TEXT[status]}</span>`;

/**
 * Cheapest GPU with a known rental price that runs the model at a precision.
 * Prefers a comfortable fit; falls back to a tight one. Returns null if none.
 */
function cheapestRental(model, precision) {
  const options = gpus
    .filter((g) => averagePrice(g) !== null)
    .map((g) => ({ gpu: g, price: averagePrice(g), verdict: getVerdict(estimateVram(model, defaultSettings(model, precision)), g) }))
    .sort((a, b) => a.price - b.price);
  return options.find((o) => o.verdict.status === "fits") ?? options.find((o) => o.verdict.status === "tight") ?? null;
}
const comboPath = (model, gpu) => `can-i-run/${model.id}/${gpu.id}/`;

/** schema.org FAQPage from [[question, plain-text answer], ...]. */
const faqLd = (qas) => ({
  "@context": "https://schema.org",
  "@type": "FAQPage",
  mainEntity: qas.map(([q, a]) => ({ "@type": "Question", name: q, acceptedAnswer: { "@type": "Answer", text: a } })),
});

/** Every VRAM size among the GPUs, smallest first. */
const VRAM_SIZES = [...new Set(gpus.map((g) => g.vram_gb))].sort((a, b) => a - b);
const bestForPath = (vram) => `best-for/${vram}gb/`;

// ---------------------------------------------------------------------------
// Page shell shared by every generated page
// ---------------------------------------------------------------------------

/**
 * @param path   page path relative to the site root, e.g. "models/flux1-dev/"
 * @param crumbs [[label, path], ...] for breadcrumbs (last one = this page)
 */
function page({ path, title, description, crumbs, body, extraLd = [] }) {
  const depth = path.split("/").filter(Boolean).length;
  const rel = "../".repeat(depth) || "./";
  const url = `${BASE_URL}/${path}`;

  const breadcrumbLd = {
    "@context": "https://schema.org",
    "@type": "BreadcrumbList",
    itemListElement: crumbs.map(([name, p], i) => ({
      "@type": "ListItem",
      position: i + 1,
      name,
      item: `${BASE_URL}/${p}`,
    })),
  };

  const crumbHtml = crumbs
    .map(([name, p], i) =>
      i === crumbs.length - 1 ? `<span aria-current="page">${esc(name)}</span>` : `<a href="${rel}${p}">${esc(name)}</a>`
    )
    .join(" › ");

  return `<!DOCTYPE html>
<html lang="en-GB">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${esc(title)}</title>
  <meta name="description" content="${esc(description)}">
  <link rel="canonical" href="${url}">
  <meta name="theme-color" content="#fcfcfb">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link rel="stylesheet" href="${FONTS_URL}">
  <link rel="icon" href="${rel}favicon.svg" type="image/svg+xml">
  <meta property="og:type" content="website">
  <meta property="og:site_name" content="willitrun">
  <meta property="og:title" content="${esc(title)}">
  <meta property="og:description" content="${esc(description)}">
  <meta property="og:url" content="${url}">
  <meta property="og:image" content="${BASE_URL}/og-image.png">
  <meta name="twitter:card" content="summary_large_image">
  <script type="application/ld+json">${JSON.stringify(breadcrumbLd)}</script>
${extraLd.map((ld) => `  <script type="application/ld+json">${JSON.stringify(ld).replace(/</g, "\\u003c")}</script>
`).join("")}  <link rel="stylesheet" href="${rel}style.css">
  <!-- Privacy-friendly visit counter (no cookies): https://willitrun.goatcounter.com -->
  <script data-goatcounter="https://willitrun.goatcounter.com/count" async src="https://gc.zgo.at/count.js"></script>
  <script>
    // Apply the theme saved by the calculator's dark-mode toggle.
    const t = localStorage.getItem("theme"); if (t) document.documentElement.dataset.theme = t;
    // Anonymous click counts for links marked data-track (see README "Privacy").
    document.addEventListener("click", (e) => {
      const el = e.target.closest("[data-track]");
      if (el) window.goatcounter?.count?.({ path: el.dataset.track, title: el.dataset.track, event: true });
    });
  </script>
</head>
<body>
  <header class="site-header">
    <div class="wrap topbar">
      <a class="wordmark" href="${rel}">willitrun</a>
      <nav class="site-nav" aria-label="Main"><a href="${rel}">Calculator</a><a href="${rel}models/">Models</a><a href="${rel}gpus/">GPUs</a><a href="https://github.com/potionxyz/willitrun">GitHub</a></nav>
    </div>
  </header>
  <main class="wrap">
    <p class="crumbs">${crumbHtml}</p>
${body(rel)}
    <p class="feedback small"><a data-track="feedback/report" href="https://github.com/potionxyz/willitrun/issues/new?template=wrong-estimate.yml&amp;link=${encodeURIComponent(url)}">Measured something different? Report it</a><span aria-hidden="true"> · </span><a data-track="feedback/request" href="https://github.com/potionxyz/willitrun/issues/new?template=add-model-or-gpu.yml">Missing a model or GPU? Ask for it</a></p>
    <p class="muted small">Estimates, not guarantees. They come from the same formulas as the calculator, explained in the <a href="https://github.com/potionxyz/willitrun#how-the-estimate-works">README</a>. Spotted a wrong number? <a href="https://github.com/potionxyz/willitrun/blob/main/CONTRIBUTING.md">Send a fix</a>. Data last checked ${dataChecked}.</p>
  </main>
  <footer class="wrap site-footer">
    <p>willitrun: VRAM, speed and rental cost for AI models</p>
    <p>Open source (MIT) · <a href="https://github.com/potionxyz/willitrun">GitHub</a></p>
  </footer>
</body>
</html>
`;
}

// ---------------------------------------------------------------------------
// Reusable fragments
// ---------------------------------------------------------------------------

function priceHtml(gpu) {
  const avg = averagePrice(gpu);
  if (avg === null) return `<p>Not commonly rented: no listing on RunPod or Vast.ai.</p>`;
  const parts = Object.entries(gpu.prices)
    .filter(([, p]) => p.usd_per_hour !== null)
    .map(([k, p]) => {
      const detail = [p.tier, p.basis].filter(Boolean).join(", ");
      return `${PROVIDER_NAMES[k] ?? k} ${usd(p.usd_per_hour)}${detail ? ` (${esc(detail)})` : ""}`;
    });
  const checked = Object.values(gpu.prices).map((p) => p.checked).sort()[0];
  return `<p><strong>≈ ${usd(avg)} per hour</strong> on average. ${parts.join(" · ")}. Last checked ${checked}; prices change often.</p>`;
}

function breakdownHtml(estimate) {
  const rows = estimate.items
    .map(
      (i) =>
        `<li${i.counted ? "" : ' class="not-counted"'}><span class="swatch ${i.kind}"></span><span>${esc(i.label)}${
          i.counted ? "" : " (unloaded before generating)"
        }</span><span class="gb">${gb(i.gb)}</span></li>`
    )
    .join("\n");
  return `<ul class="breakdown">${rows}<li class="total"><span>Estimated peak</span><span class="gb">${gb(estimate.totalGB)}</span></li></ul>`;
}

function unverifiedNote(...entries) {
  const names = entries.filter((e) => !e.verified).map((e) => esc(e.name));
  return names.length
    ? `<p class="muted small">⚠ Some numbers for ${names.join(" and ")} haven't been verified against a primary source yet (see <a href="https://github.com/potionxyz/willitrun/tree/main/data">the data files</a>).</p>`
    : "";
}

// ---------------------------------------------------------------------------
// Page: Can I run <model> on <gpu>?
// ---------------------------------------------------------------------------

function comboPage(model, gpu) {
  const results = evaluate(model, gpu);
  const best = bestFit(results);
  const q4 = results.find((r) => r.precision === "q4");
  const shown = best ?? q4; // the setup we explain in detail
  const speed = relativeSpeed(model, shown.estimate, gpu, refGpu);
  const article = withArticle(gpu.name);

  // The one-sentence answer, which is also the meta description.
  let answer;
  if (best?.precision === "fp16" && best.verdict.status === "fits") {
    answer = `Yes. ${model.name} fits on ${article} even at full FP16 precision, using about ${gb(best.estimate.totalGB)} of ${gpu.vram_gb} GB.`;
  } else if (best) {
    answer =
      best.verdict.status === "tight"
        ? `Just about, at ${PRECISION_LABELS[best.precision]}. ${model.name} needs about ${gb(best.estimate.totalGB)} of the ${gpu.vram_gb} GB on ${article}, leaving under 10% to spare.`
        : `Yes, at ${PRECISION_LABELS[best.precision]}. ${model.name} needs about ${gb(best.estimate.totalGB)} of the ${gpu.vram_gb} GB on ${article}.`;
  } else if (q4.verdict.offloadPossible) {
    answer = `Not fully in VRAM. Even at Q4, ${model.name} needs about ${gb(q4.estimate.totalGB)}, more than the ${gpu.vram_gb} GB on ${article}. It may still run slowly with CPU offloading.`;
  } else {
    answer = `No. Even at Q4, ${model.name} needs about ${gb(q4.estimate.totalGB)}, far more than the ${gpu.vram_gb} GB on ${article}.`;
  }
  const status = best ? best.verdict.status : "wont-fit";

  // Other GPUs: those that fit this model at FP16, cheapest rental first.
  const fp16Fits = gpus
    .filter((g) => g.id !== gpu.id)
    .map((g) => ({ g, r: evaluate(model, g)[0] }))
    .filter(({ r }) => r.verdict.status === "fits");

  const precisionRows = results
    .map(({ precision, estimate, verdict }) => {
      const free = verdict.headroomGB >= 0 ? `${gb(verdict.headroomGB)} free` : `${gb(-verdict.headroomGB)} short`;
      return `<tr><td>${PRECISION_LABELS[precision]}</td><td class="num">${gb(estimate.totalGB)}</td><td class="num">${free}</td><td>${pill(
        verdict.status
      )}${verdict.offloadPossible ? " <span class=\"muted small\">(offloading may work)</span>" : ""}</td><td><a href="${calculatorLink(
        "REL",
        model,
        gpu,
        precision
      )}">Open</a></td></tr>`;
    })
    .join("\n");

  const speedText = gpu.id === refGpu.id
    ? `The ${esc(gpu.name)} is the reference card: other GPUs' speeds are shown relative to it.` +
      (speed.tokensPerSecond ? ` Expect roughly ${Math.round(speed.tokensPerSecond[0])}–${Math.round(speed.tokensPerSecond[1])} tokens/s when generating.` : "")
    : `≈ ${speed.ratioRange[0].toFixed(1)}–${speed.ratioRange[1].toFixed(1)}× the speed of an ${esc(refGpu.name)} (based on ${speed.basis})` +
    (speed.tokensPerSecond
      ? `, roughly ${Math.round(speed.tokensPerSecond[0])}–${Math.round(speed.tokensPerSecond[1])} tokens/s when generating`
      : "") +
    (best ? "." : ". If it only runs with offloading, expect it to be far slower.");

  const path = comboPath(model, gpu);
  return page({
    path,
    title: `Can I run ${model.name} on ${article}? | willitrun`,
    description: answer,
    extraLd: [faqLd([[`Can I run ${model.name} on ${article}?`, answer]])],
    crumbs: [
      ["Home", ""],
      [model.name, `models/${model.id}/`],
      [gpu.name, path],
    ],
    body: (rel) =>
      `
    <section class="page-head">
      <h1>Can I run ${esc(model.name)} on ${esc(article)}?</h1>
      <div class="verdict-row">${pill(status).replace("pill", "verdict")}<span class="answer">${esc(answer)}</span></div>
      ${ramNoteHtml(model, [shown.precision])}
      <p class="muted small">Assumes ${esc(workloadText(model))}${
        model.type === "llm" ? "" : ", text encoders at the same precision as the model (their usual precision for FP16) and unloaded before generating, as ComfyUI does when VRAM is short"
      }. <a href="${calculatorLink(rel, model, gpu, shown.precision)}">Change the settings in the calculator →</a></p>
    </section>

    <section class="section">
      <h2>VRAM needed at each precision</h2>
      <div class="table-scroll"><table>
        <thead><tr><th>Precision</th><th>VRAM needed</th><th>${esc(gpu.vram_gb)} GB card</th><th>Verdict</th><th>Calculator</th></tr></thead>
        <tbody>${precisionRows.replaceAll('href="REL', `href="${rel}`)}</tbody>
      </table></div>
    </section>

    <section class="section">
      <h2>Where the memory goes at ${PRECISION_LABELS[shown.precision]}</h2>
      ${breakdownHtml(shown.estimate)}
    </section>

    <section class="section">
      <div class="stats">
      <div class="stat"><h2>Speed <span class="approx">rough estimate</span></h2><p>${speedText}</p></div>
      <div class="stat"><h2>Renting ${esc(article)}</h2>${priceHtml(gpu)}</div>
      </div>
    </section>

    <section class="section">
      <h2>Other GPUs that run ${esc(model.name)} at full FP16</h2>
      ${
        fp16Fits.length
          ? `<ul class="link-list">${fp16Fits
              .sort((a, b) => (averagePrice(a.g) ?? Infinity) - (averagePrice(b.g) ?? Infinity))
              .map(
                ({ g, r }) =>
                  `<li><a href="${rel}${comboPath(model, g)}">${esc(g.name)}</a> <span class="muted">${gb(r.estimate.totalGB)} of ${g.vram_gb} GB${
                    averagePrice(g) !== null ? ` · ≈ ${usd(averagePrice(g))}/h` : ""
                  }</span></li>`
              )
              .join("")}</ul>`
          : `<p>None of the GPUs we track can hold ${esc(model.name)} at FP16 with 10% to spare.</p>`
      }
      <p><a href="${rel}models/${model.id}/">All GPUs for ${esc(model.name)}</a> · <a href="${rel}gpus/${gpu.id}/">Everything the ${esc(gpu.name)} can run</a></p>
    </section>
    ${unverifiedNote(model, gpu)}`,
  });
}

// ---------------------------------------------------------------------------
// Page: <model> VRAM requirements
// ---------------------------------------------------------------------------

function verdictGridRows(rowItems, getModelGpu, rel, labelFor) {
  return rowItems
    .map((item) => {
      const [model, gpu] = getModelGpu(item);
      const cells = evaluate(model, gpu)
        .map((r) => `<td><a class="pill-link" href="${rel}${comboPath(model, gpu)}">${pill(r.verdict.status)}</a></td>`)
        .join("");
      return `<tr><td>${labelFor(item, rel)}</td>${cells}</tr>`;
    })
    .join("\n");
}

const precisionHeader = PRECISIONS.map((p) => `<th>${PRECISION_LABELS[p]}</th>`).join("");

function modelPage(model) {
  const path = `models/${model.id}/`;
  const encoders = model.components.filter((c) => c.role === "text_encoder");

  // VRAM by precision (default workload). "All loaded" = nothing unloaded.
  const byPrecision = PRECISIONS.map((precision) => {
    const s = defaultSettings(model, precision);
    const unloaded = estimateVram(model, s);
    const allLoaded = estimateVram(model, { ...s, unloadEncoder: false });
    const part = (kind) => unloaded.items.filter((i) => i.kind === kind).reduce((a, i) => a + i.gb, 0);
    const encGB = unloaded.items.filter((i) => i.kind === "component" && i.counted === false).reduce((a, i) => a + i.gb, 0);
    return { precision, weights: part("weights"), comps: part("component"), encGB, work: part("activations"), unloaded, allLoaded };
  });

  const fp8 = byPrecision.find((r) => r.precision === "fp8");
  const description =
    model.type === "llm"
      ? `${model.name} needs about ${gb(byPrecision[0].unloaded.totalGB)} of VRAM at FP16 and ${gb(
          byPrecision[3].unloaded.totalGB
        )} at Q4 (${model.llm.default_context.toLocaleString("en-GB")}-token context). See which GPUs can run it.`
      : `${model.name} needs about ${gb(fp8.unloaded.totalGB)} of VRAM at FP8 and ${gb(
          byPrecision[3].unloaded.totalGB
        )} at Q4 (${workloadText(model)}). See which GPUs can run it, and what renting one costs.`;

  const isLlm = model.type === "llm";
  const tableHead = isLlm
    ? `<tr><th>Precision</th><th>Weights</th><th>KV cache</th><th>Peak VRAM</th></tr>`
    : `<tr><th>Precision</th><th>Model weights</th><th>Text encoders + VAE</th><th>Activations</th><th>Peak (encoder unloaded)</th><th>Peak (all loaded)</th></tr>`;
  const tableRows = byPrecision
    .map((r) =>
      isLlm
        ? `<tr><td>${PRECISION_LABELS[r.precision]}</td><td class="num">${gb(r.weights)}</td><td class="num">${gb(r.work)}</td><td class="num"><strong>${gb(
            r.unloaded.totalGB
          )}</strong></td></tr>`
        : `<tr><td>${PRECISION_LABELS[r.precision]}</td><td class="num">${gb(r.weights)}</td><td class="num">${gb(r.comps)}</td><td class="num">${gb(
            r.work
          )}</td><td class="num"><strong>${gb(r.unloaded.totalGB)}</strong></td><td class="num">${gb(r.allLoaded.totalGB)}</td></tr>`
    )
    .join("\n");

  // For LLMs, show how the KV cache grows with context.
  const contextTable = isLlm
    ? `<section class="section"><h2>How context length adds up (KV cache, FP16)</h2><div class="table-scroll"><table>
        <thead><tr><th>Context</th><th>KV cache</th><th>Total at Q4</th></tr></thead><tbody>${[4096, 8192, 32768, 131072]
          .filter((n) => n <= model.llm.max_context)
          .map((n) => {
            const e = estimateVram(model, { ...defaultSettings(model, "q4"), contextLength: n });
            const kv = e.items.find((i) => i.kind === "activations").gb;
            return `<tr><td class="num">${n.toLocaleString("en-GB")} tokens</td><td class="num">${gb(kv)}</td><td class="num">${gb(e.totalGB)}</td></tr>`;
          })
          .join("")}</tbody></table></div></section>`
    : "";

  const parts = [
    `${esc(model.name)} is ${model.type === "llm" ? "a large language model" : withArticle(`${model.type} generation model`)} with ${model.params_b} billion parameters.`,
    encoders.length
      ? ` It also loads the ${encoders.map((c) => `${esc(c.name)} (${c.params_b}B)`).join(" and ")} to read your prompt, plus a VAE to turn the result into ${
          model.type === "video" ? "video frames" : "pixels"
        }.`
      : "",
  ].join("");

  const cheapFp16 = cheapestRental(model, "fp16");
  const cheapAny = PRECISIONS.map((p) => ({ p, c: cheapestRental(model, p) })).filter((x) => x.c).sort((a, b) => a.c.price - b.c.price)[0];
  const cheapestLead = cheapFp16
    ? `<p class="answer">Cheapest GPU to rent that runs it at FP16: <strong>${esc(cheapFp16.gpu.name)}</strong>, about ${usd(cheapFp16.price)} per hour.${
        cheapAny && cheapAny.c.gpu.id !== cheapFp16.gpu.id
          ? ` At ${PRECISION_LABELS[cheapAny.p]}, ${withArticle(cheapAny.c.gpu.name)} at about ${usd(cheapAny.c.price)} per hour is enough.`
          : ""
      }</p>`
    : cheapAny
    ? `<p class="answer">No listed GPU runs it at FP16 on its own. Cheapest option: <strong>${esc(cheapAny.c.gpu.name)}</strong> at ${PRECISION_LABELS[cheapAny.p]}, about ${usd(cheapAny.c.price)} per hour.</p>`
    : "";

  return page({
    path,
    title: `${model.name} VRAM requirements: FP16, FP8 & Q4 | willitrun`,
    description,
    crumbs: [
      ["Home", ""],
      ["Models", "models/"],
      [model.name, path],
    ],
    body: (rel) => `
    <section class="page-head prose">
      <h1>${esc(model.name)} VRAM requirements</h1>
      <p>${parts}</p>
      ${cheapestLead}
      ${ramNoteHtml(model, ["fp8", "q4"])}
      <p>The figures below assume ${esc(workloadText(model))}. <a href="${rel}?model=${model.id}">Try other settings in the calculator →</a></p>
    </section>

    <section class="section">
      <h2>Cheapest GPU to rent for ${esc(model.name)}</h2>
      <div class="table-scroll"><table>
        <thead><tr><th>Precision</th><th>Cheapest GPU that fits</th><th>VRAM needed</th><th>Avg. $/hour</th></tr></thead>
        <tbody>${PRECISIONS.map((p) => {
          const c = cheapestRental(model, p);
          const need = estimateVram(model, defaultSettings(model, p)).totalGB;
          return c
            ? `<tr><td>${PRECISION_LABELS[p]}</td><td><a href="${rel}${comboPath(model, c.gpu)}">${esc(c.gpu.name)}</a>${c.verdict.status === "tight" ? ` ${pill("tight")}` : ""}</td><td class="num">${gb(need)}</td><td class="num">≈ ${usd(c.price)}</td></tr>`
            : `<tr><td>${PRECISION_LABELS[p]}</td><td class="muted">No single listed GPU</td><td class="num">${gb(need)}</td><td class="num">—</td></tr>`;
        }).join("")}</tbody>
      </table></div>
      <p class="muted small">Average of RunPod and Vast.ai prices where both list the card. Check the provider before renting; prices change often.</p>
    </section>

    <section class="section">
      <h2>VRAM needed by precision</h2>
      <div class="table-scroll"><table><thead>${tableHead}</thead><tbody>${tableRows}</tbody></table></div>
    </section>
    ${contextTable}
    <section class="section">
      <h2>Which GPUs can run ${esc(model.name)}?</h2>
      <p class="muted small">Click a verdict for the full breakdown on that GPU.</p>
      <div class="table-scroll"><table>
        <thead><tr><th>GPU</th>${precisionHeader}</tr></thead>
        <tbody>${verdictGridRows(gpus, (g) => [model, g], rel, (g) => `${esc(g.name)}`)}</tbody>
      </table></div>
    </section>
    <p class="muted small">Source: <a href="${esc(model.source)}">${esc(model.source)}</a></p>
    ${unverifiedNote(model)}`,
  });
}

// ---------------------------------------------------------------------------
// Page: What can the <gpu> run?
// ---------------------------------------------------------------------------

function gpuPage(gpu) {
  const path = `gpus/${gpu.id}/`;
  const fitsAtFp16 = models.filter((m) => evaluate(m, gpu)[0].verdict.status !== "wont-fit");
  const fitsAtQ4 = models.filter((m) => evaluate(m, gpu)[3].verdict.status !== "wont-fit");
  const description = `The ${gpu.name} can run ${fitsAtFp16.length} of ${models.length} popular AI models at FP16 and ${fitsAtQ4.length} at Q4. See FLUX, Wan, SDXL and LLM VRAM fits, speed and rental prices.`;

  return page({
    path,
    title: `What AI models can the ${gpu.name} run? | willitrun`,
    description,
    crumbs: [
      ["Home", ""],
      ["GPUs", "gpus/"],
      [gpu.name, path],
    ],
    body: (rel) => `
    <section class="page-head prose">
      <h1>What AI models can the ${esc(gpu.name)} run?</h1>
      <p>The ${esc(gpu.name)} has <strong>${gpu.vram_gb} GB of VRAM</strong>, ${gpu.bandwidth_gbps} GB/s of memory bandwidth and about ${gpu.fp16_tflops} FP16 tensor TFLOPS.
      It fits ${fitsAtFp16.length} of the ${models.length} models we track at full FP16 precision, and ${fitsAtQ4.length} at Q4.
      See also: <a href="${rel}${bestForPath(gpu.vram_gb)}">the best AI models for ${gpu.vram_gb} GB of VRAM</a>.</p>
    </section>

    <section class="section">
      <h2>Model compatibility</h2>
      <p class="muted small">Default settings for each model. Click a verdict for the full breakdown.</p>
      <div class="table-scroll"><table>
        <thead><tr><th>Model</th>${precisionHeader}</tr></thead>
        <tbody>${verdictGridRows(models, (m) => [m, gpu], rel, (m, r) => `<a href="${r}models/${m.id}/">${esc(m.name)}</a> <span class="muted small">${TYPE_LABELS[m.type]}</span>`)}</tbody>
      </table></div>
    </section>

    <section class="section">
      <h2>Renting ${esc(withArticle(gpu.name))}</h2>
      ${priceHtml(gpu)}
    </section>
    <p class="muted small">Specs source: <a href="${esc(gpu.source)}">${esc(gpu.source)}</a></p>
    ${unverifiedNote(gpu)}`,
  });
}

// ---------------------------------------------------------------------------
// "Best for N GB" pages: what runs on a given amount of VRAM
// ---------------------------------------------------------------------------

/** For each model: the best precision that fits `vram` GB, or the cheapest rental if none. */
function bestForRows(vram) {
  const card = { vram_gb: vram };
  return models.map((model) => {
    const results = PRECISIONS.map((precision) => {
      const estimate = estimateVram(model, defaultSettings(model, precision));
      return { precision, estimate, verdict: getVerdict(estimate, card) };
    });
    return { model, best: bestFit(results), q4: results.at(-1) };
  });
}

function bestForSummary(vram, rows) {
  const fit = rows.filter((r) => r.best);
  const full = fit.filter((r) => r.best.precision === "fp16");
  return { fit, full, text: `On ${vram} GB of VRAM you can run ${fit.length} of ${models.length} popular AI models${full.length ? ` (${full.length} at full FP16 precision)` : ""}` };
}

function bestForPage(vram) {
  const path = bestForPath(vram);
  const rows = bestForRows(vram);
  const { fit, text } = bestForSummary(vram, rows);
  const cards = gpus.filter((g) => g.vram_gb === vram);
  // Two examples per type: the largest models that fit (most impressive answer).
  const names = (type) =>
    fit.filter((r) => r.model.type === type).sort((a, b) => b.model.params_b - a.model.params_b).slice(0, 2).map((r) => r.model.name);
  const examples = [["image", "image"], ["video", "video"], ["llm", "LLM"]]
    .filter(([t]) => names(t).length)
    .map(([t, label]) => `${names(t).join(" and ")} (${label})`);
  const description = `${text}${examples.length ? `, including ${examples.join(", ")}` : ""}.`;
  const i = VRAM_SIZES.indexOf(vram);
  const neighbours = [VRAM_SIZES[i - 1], VRAM_SIZES[i + 1]].filter(Boolean);

  const table = (type, rel) => {
    const typeRows = rows.filter((r) => r.model.type === type);
    if (!typeRows.length) return "";
    return `<section class="section">
      <h2>${TYPE_LABELS[type]} models</h2>
      <div class="table-scroll"><table>
        <thead><tr><th>Model</th><th>Best precision</th><th>VRAM used</th><th>Verdict</th></tr></thead>
        <tbody>${typeRows
          .map(({ model, best, q4 }) => {
            const name = `<a href="${rel}models/${model.id}/">${esc(model.name)}</a>${
              type === "video" ? ` <span class="muted small">${esc(workloadText(model))}</span>` : ""
            }`;
            if (best) {
              const link = cards[0] ? `<a href="${rel}${comboPath(model, cards[0])}">${pill(best.verdict.status)}</a>` : pill(best.verdict.status);
              return `<tr><td>${name}</td><td>${PRECISION_LABELS[best.precision]}</td><td class="num">${gb(best.estimate.totalGB)}</td><td>${link}</td></tr>`;
            }
            const rent = cheapestRental(model, "q4");
            const note = rent ? ` <span class="muted small">rent ${esc(withArticle(rent.gpu.name))} ≈ ${usd(rent.price)}/h</span>` : "";
            return `<tr><td>${name}</td><td>—</td><td class="num">${gb(q4.estimate.totalGB)} at Q4</td><td>${pill("wont-fit")}${note}</td></tr>`;
          })
          .join("")}</tbody>
      </table></div>
    </section>`;
  };

  return page({
    path,
    title: `Best AI models for ${vram} GB VRAM: image, video & LLM | willitrun`,
    description,
    crumbs: [
      ["Home", ""],
      ["By VRAM", "best-for/"],
      [`${vram} GB`, path],
    ],
    extraLd: [faqLd([[`What AI models can I run on ${vram} GB of VRAM?`, description]])],
    body: (rel) => `
    <section class="page-head prose">
      <h1>Which AI models run on ${vram} GB of VRAM?</h1>
      <p>${esc(text)}. Each row shows the highest precision that fits with the model's default settings${
        rows.some((r) => r.model.type !== "llm") ? " (image and video models with the text encoder unloaded, as ComfyUI does)" : ""
      }.</p>
      <p>GPUs with ${vram} GB: ${cards.map((g) => `<a href="${rel}gpus/${g.id}/">${esc(g.name)}</a>`).join(", ")}.</p>
    </section>
    ${["image", "video", "llm"].map((t) => table(t, rel)).join("\n")}
    <p class="muted small">Other sizes: ${neighbours.map((v) => `<a href="${rel}${bestForPath(v)}">${v} GB</a>`).join(" · ")} · <a href="${rel}best-for/">all sizes</a>. For other resolutions, frame counts or context lengths, <a href="${rel}">use the calculator</a>.</p>`,
  });
}

function bestForIndex() {
  const path = "best-for/";
  return page({
    path,
    title: "Which AI models can I run? By VRAM: 8 GB to 141 GB | willitrun",
    description: `Which image, video and LLM models run on 8, 12, 16, 24, 32, 48 and 80 GB of VRAM, at the best precision that fits.`,
    crumbs: [
      ["Home", ""],
      ["By VRAM", path],
    ],
    body: (rel) => `
    <section class="page-head prose">
      <h1>Which AI models can I run, by VRAM</h1>
      <ul class="link-list">${VRAM_SIZES.map((v) => {
        const { fit } = bestForSummary(v, bestForRows(v));
        return `<li><a href="${rel}${bestForPath(v)}">Best AI models for ${v} GB</a> <span class="muted">${fit.length} of ${models.length} models fit</span></li>`;
      }).join("")}</ul>
    </section>`,
  });
}

// ---------------------------------------------------------------------------
// Index pages
// ---------------------------------------------------------------------------

function modelsIndex() {
  const path = "models/";
  return page({
    path,
    title: "AI model VRAM requirements: image, video & LLM | willitrun",
    description: "VRAM requirements for FLUX.2, SDXL, Wan 2.2, LTX-2.3, HunyuanVideo, Llama and Qwen3 at FP16, FP8, Q8 and Q4, and which GPUs can run each one.",
    crumbs: [
      ["Home", ""],
      ["Models", path],
    ],
    body: (rel) => `
    <section class="page-head prose">
      <h1>AI model VRAM requirements</h1>
      ${["image", "video", "llm"]
        .map(
          (type) => `<h2>${TYPE_LABELS[type]} models</h2><ul class="link-list">${models
            .filter((m) => m.type === type)
            .map((m) => {
              const q4 = estimateVram(m, defaultSettings(m, "q4")).totalGB;
              const fp16 = estimateVram(m, defaultSettings(m, "fp16")).totalGB;
              return `<li><a href="${rel}models/${m.id}/">${esc(m.name)}</a> <span class="muted">${gb(q4)} (Q4) to ${gb(fp16)} (FP16)</span></li>`;
            })
            .join("")}</ul>`
        )
        .join("\n")}
    </section>`,
  });
}

function gpusIndex() {
  const path = "gpus/";
  const sorted = [...gpus].sort((a, b) => a.vram_gb - b.vram_gb);
  return page({
    path,
    title: "Which AI models can my GPU run? RTX 4060 to H200 | willitrun",
    description: "See which image, video and LLM models fit on the RTX 3060, 4060 Ti, 4070, 4080, 3090, 4090, 5090, L4, A6000, L40S, A100 and H100, with rental prices.",
    crumbs: [
      ["Home", ""],
      ["GPUs", path],
    ],
    body: (rel) => `
    <section class="page-head prose">
      <h1>Which AI models can my GPU run?</h1>
      <div class="table-scroll"><table>
        <thead><tr><th>GPU</th><th>VRAM</th><th>Bandwidth</th><th>Rental</th></tr></thead>
        <tbody>${sorted
          .map((g) => {
            const p = averagePrice(g);
            return `<tr><td><a href="${rel}gpus/${g.id}/">${esc(g.name)}</a></td><td class="num">${g.vram_gb} GB</td><td class="num">${g.bandwidth_gbps} GB/s</td><td class="num">${
              p === null ? "—" : `≈ ${usd(p)}/h`
            }</td></tr>`;
          })
          .join("")}</tbody>
      </table></div>
    </section>`,
  });
}

// ---------------------------------------------------------------------------
// Write everything
// ---------------------------------------------------------------------------

function write(path, html) {
  const file = join(OUT, path, path.endsWith(".xml") ? "" : "index.html");
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, html);
}

rmSync(OUT, { recursive: true, force: true });
mkdirSync(OUT, { recursive: true });

// 1. Copy the calculator itself.
for (const item of ["style.css", "favicon.svg", "og-image.png", ".nojekyll", "src", "data", "google5a0d3b569049f53f.html"]) {
  if (existsSync(join(ROOT, item))) cpSync(join(ROOT, item), join(OUT, item), { recursive: true });
}

// The homepage's FAQ also goes into FAQPage structured data, built from the
// <details> in index.html so the two never disagree.
const plain = (html) => html.replace(/<[^>]+>/g, "").replace(/&amp;/g, "&").replace(/&nbsp;/g, " ").replace(/\s+/g, " ").trim();
const home = readFileSync(join(ROOT, "index.html"), "utf8");
const homeFaq = [...home.matchAll(/<summary><h3>(.*?)<\/h3><\/summary>\s*<p>([\s\S]*?)<\/p>/g)].map((m) => [plain(m[1]), plain(m[2])]);
if (homeFaq.length < 5) throw new Error(`Expected the homepage FAQ, found ${homeFaq.length} questions`);
writeFileSync(
  join(OUT, "index.html"),
  home.replace("</head>", `  <script type="application/ld+json">${JSON.stringify(faqLd(homeFaq)).replace(/</g, "\\u003c")}</script>\n</head>`)
);

// 2. Generate pages, remembering every URL for the sitemap.
const urls = [{ path: "", lastmod: dataChecked }];
const add = (path, html, lastmod) => {
  write(path, html);
  urls.push({ path, lastmod });
};

add("models/", modelsIndex(), dataChecked);
add("gpus/", gpusIndex(), dataChecked);
add("best-for/", bestForIndex(), dataChecked);
for (const v of VRAM_SIZES) add(bestForPath(v), bestForPage(v), dataChecked);
for (const m of models) add(`models/${m.id}/`, modelPage(m), maxDate(m.checked, ...gpus.map(gpuChecked)));
for (const g of gpus) add(`gpus/${g.id}/`, gpuPage(g), maxDate(gpuChecked(g), ...models.map((m) => m.checked)));
for (const m of models) for (const g of gpus) add(comboPath(m, g), comboPage(m, g), maxDate(m.checked, gpuChecked(g)));

// 3. Sitemap so search engines find every page.
const sitemap = `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${urls.map((u) => `  <url><loc>${BASE_URL}/${u.path}</loc>${u.lastmod ? `<lastmod>${u.lastmod}</lastmod>` : ""}</url>`).join("\n")}
</urlset>
`;
writeFileSync(join(OUT, "sitemap.xml"), sitemap);

// 4. llms.txt: a short plain-text guide for AI assistants and agents.
const llms = `# willitrun

> Free, open-source calculator that estimates whether an AI image, video or LLM model fits a GPU's VRAM, how fast it runs relative to an RTX 4070, and what a GPU that fits costs to rent (RunPod and Vast.ai). Static site, no sign-up.

Estimates count weights at FP16/FP8/Q8/Q4, text encoders, the VAE, activations or KV cache, and 0.8 GB of overhead. Activation estimates for image/video models are rough (about ±50%). Data last checked ${dataChecked}.

## Tools
- [Calculator](${BASE_URL}/): pick a model, precision, GPU, resolution/frames or context length
- [All models](${BASE_URL}/models/): VRAM by precision for every model
- [All GPUs](${BASE_URL}/gpus/): which models each GPU can run, with rental prices
- [By VRAM](${BASE_URL}/best-for/): which models run on 8, 12, 16, 24, 32, 48 or 80 GB, at the best precision that fits

## Models
${models.map((m) => `- [${m.name.replace(/[[\]]/g, "\\$&")} VRAM requirements](${BASE_URL}/models/${m.id}/): ${TYPE_LABELS[m.type].toLowerCase()} model, ${m.params_b}B parameters`).join("\n")}

## GPUs
${gpus.map((g) => `- [${g.name}](${BASE_URL}/gpus/${g.id}/): ${g.vram_gb} GB`).join("\n")}

## Source
- [GitHub repository, formulas and data](https://github.com/potionxyz/willitrun)
`;
writeFileSync(join(OUT, "llms.txt"), llms);

console.log(`Generated ${urls.length - 1} pages + sitemap in ${OUT}`);
