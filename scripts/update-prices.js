// update-prices.js — fetches current rental prices and updates data/gpus.json.
//
// Usage:  node scripts/update-prices.js [--dry-run] [--summary file.md]
//
//   RunPod:  the Secure Cloud on-demand price from the structured data
//            (JSON-LD) on https://www.runpod.io/pricing
//   Vast.ai: the median price of live single-GPU on-demand offers with the
//            right amount of VRAM, from the public offers API
//
// A GitHub Action (.github/workflows/update-prices.yml) runs this every week,
// runs the tests, and commits the new prices if they pass.
//
// Safety rules:
// - If a source can't be read at all (site down, layout changed), the script
//   fails loudly instead of wiping prices.
// - If one GPU has no listing this time, its old price is kept and the
//   summary says so. A price is only set to null by hand.
// - A price that jumps above 2.5x or below 0.4x the old one is not applied
//   (probably a glitch or a strange listing); it's flagged for a human.

import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const GPUS_FILE = new URL("../data/gpus.json", import.meta.url);
const RUNPOD_URL = "https://www.runpod.io/pricing";
const VAST_URL = "https://console.vast.ai/api/v0/bundles/";

/**
 * How each provider names our GPUs. RunPod: the id in its pricing page's
 * structured data ("#gpu-<id>"); null = RunPod doesn't rent it.
 * Vast.ai: the gpu_name values its API uses (some cards have two).
 * Every GPU in data/gpus.json must be listed here (a test checks this).
 */
export const PROVIDER_IDS = {
  "rtx-4060": { runpod: null, vastai: ["RTX 4060"] },
  "rtx-3060-ti": { runpod: null, vastai: ["RTX 3060 Ti"] },
  "rtx-3070": { runpod: null, vastai: ["RTX 3070"] },
  "rtx-3080": { runpod: null, vastai: ["RTX 3080"] },
  "rtx-3060-12gb": { runpod: null, vastai: ["RTX 3060"] },
  "rtx-4070": { runpod: null, vastai: ["RTX 4070"] },
  "rtx-4070-super": { runpod: null, vastai: ["RTX 4070S"] },
  "rtx-5070": { runpod: null, vastai: ["RTX 5070"] },
  "rtx-4060-ti-16gb": { runpod: null, vastai: ["RTX 4060 Ti"] },
  "rtx-5060-ti-16gb": { runpod: null, vastai: ["RTX 5060 Ti"] },
  "rtx-4070-ti-super": { runpod: null, vastai: ["RTX 4070S Ti"] },
  "rtx-5070-ti": { runpod: null, vastai: ["RTX 5070 Ti"] },
  "rtx-4080": { runpod: null, vastai: ["RTX 4080"] },
  "rtx-5080": { runpod: null, vastai: ["RTX 5080"] },
  "rtx-3090": { runpod: "rtx-3090", vastai: ["RTX 3090"] },
  "rtx-4090": { runpod: "rtx-4090", vastai: ["RTX 4090"] },
  "rtx-5090": { runpod: "rtx-5090", vastai: ["RTX 5090"] },
  l4: { runpod: "l4", vastai: ["L4"] },
  a40: { runpod: "a40", vastai: ["A40"] },
  "rtx-a6000": { runpod: "rtx-a6000", vastai: ["RTX A6000"] },
  "rtx-6000-ada": { runpod: "rtx-6000-ada", vastai: ["RTX 6000Ada"] },
  l40s: { runpod: "l40s", vastai: ["L40S"] },
  "a100-80gb-sxm": { runpod: "a100-sxm", vastai: ["A100 SXM4"] },
  "h100-80gb-sxm": { runpod: "h100-sxm", vastai: ["H100 SXM"] },
  "h200-141gb-sxm": { runpod: "h200", vastai: ["H200"] },
  "rtx-pro-6000": { runpod: "rtx-pro-6000", vastai: ["RTX PRO 6000 WS", "RTX PRO 6000 S"] },
};

// ---------------------------------------------------------------------------
// Pure helpers (unit-tested in tests/prices.test.js)
// ---------------------------------------------------------------------------

export function median(values) {
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

/**
 * Secure Cloud prices from the RunPod pricing page HTML, as
 * { "<runpod id>": usdPerHour }. Reads the page's JSON-LD Product entries.
 */
export function parseRunpod(html) {
  const prices = {};
  const blocks = html.matchAll(/<script[^>]*application\/ld\+json[^>]*>([\s\S]*?)<\/script>/g);
  const visit = (node) => {
    if (Array.isArray(node)) return node.forEach(visit);
    if (!node || typeof node !== "object") return;
    const id = typeof node["@id"] === "string" && node["@id"].match(/#gpu-([a-z0-9-]+)$/)?.[1];
    if (node["@type"] === "Product" && id) {
      const offers = node.offers?.offers ?? [];
      const secure = offers.find((o) => o.name === "Secure Cloud");
      const price = Number(secure?.price);
      if (Number.isFinite(price) && price > 0) prices[id] = price;
    }
    Object.values(node).forEach(visit);
  };
  for (const [, json] of blocks) {
    try {
      visit(JSON.parse(json));
    } catch {
      // Ignore unrelated or malformed JSON-LD blocks.
    }
  }
  return prices;
}

/**
 * Median Vast.ai price for offers whose VRAM is within 10% of `vramGB`
 * (listings report slightly less than the card's size, e.g. 45 GB for a
 * 48 GB L40S, and some cards come in other sizes, e.g. 40 GB A100s).
 */
export function summariseVast(offers, vramGB) {
  const matching = offers.filter((o) => Math.abs(o.gpu_ram / 1024 - vramGB) <= vramGB * 0.1 && o.dph_total > 0);
  if (!matching.length) return null;
  return { price: Math.round(median(matching.map((o) => o.dph_total)) * 1000) / 1000, count: matching.length };
}

/** True if a new price is too far from the old one to apply automatically. */
export const isSuspicious = (oldPrice, newPrice) => oldPrice > 0 && (newPrice / oldPrice > 2.5 || newPrice / oldPrice < 0.4);

export const vastBasis = (count) => (count === 1 ? "only 1 live offer" : `median of ${count} live offers`);

// ---------------------------------------------------------------------------
// Fetching
// ---------------------------------------------------------------------------

async function fetchRunpod() {
  const res = await fetch(RUNPOD_URL, { headers: { "User-Agent": "Mozilla/5.0 (compatible; willitrun-price-check)" } });
  if (!res.ok) throw new Error(`RunPod pricing page: HTTP ${res.status}`);
  const prices = parseRunpod(await res.text());
  // Sanity check: if the page layout changed, fail instead of dropping prices.
  if (Object.keys(prices).length < 5) throw new Error("RunPod pricing page: found fewer than 5 GPU prices; has the page changed?");
  return prices;
}

async function fetchVastOffers(gpuName) {
  const q = {
    gpu_name: { eq: gpuName },
    num_gpus: { eq: 1 },
    rentable: { eq: true },
    rented: { eq: false },
    type: "on-demand",
    limit: 1000,
  };
  const res = await fetch(`${VAST_URL}?q=${encodeURIComponent(JSON.stringify(q))}`);
  if (!res.ok) throw new Error(`Vast.ai (${gpuName}): HTTP ${res.status}`);
  return (await res.json()).offers ?? [];
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

async function main() {
  const args = process.argv.slice(2);
  const dryRun = args.includes("--dry-run");
  const summaryFile = args.includes("--summary") ? args[args.indexOf("--summary") + 1] : null;
  const today = new Date().toISOString().slice(0, 10);

  const data = JSON.parse(readFileSync(GPUS_FILE, "utf8"));
  const runpod = await fetchRunpod();
  const changes = []; // [gpu name, provider, old, new]
  const missing = []; // [gpu name, provider]
  const skipped = []; // [gpu name, provider, old, new]: too big a jump to apply
  let vastErrors = 0;

  for (const gpu of data.gpus) {
    const ids = PROVIDER_IDS[gpu.id];
    if (!ids) throw new Error(`No provider ids for "${gpu.id}": add it to PROVIDER_IDS in scripts/update-prices.js`);

    // RunPod
    const rp = gpu.prices.runpod;
    if (ids.runpod) {
      const price = runpod[ids.runpod];
      if (price === undefined) missing.push([gpu.name, "RunPod"]);
      else if (isSuspicious(rp.usd_per_hour, price)) skipped.push([gpu.name, "RunPod", rp.usd_per_hour, price]);
      else {
        if (price !== rp.usd_per_hour) changes.push([gpu.name, "RunPod", rp.usd_per_hour, price]);
        Object.assign(rp, { usd_per_hour: price, tier: "Secure Cloud", checked: today, verified: true });
      }
    } else {
      rp.checked = today; // still not offered
    }

    // Vast.ai
    let offers = [];
    try {
      for (const name of ids.vastai) offers.push(...(await fetchVastOffers(name)));
    } catch (err) {
      vastErrors++;
      console.error(err.message);
      missing.push([gpu.name, "Vast.ai"]);
      continue;
    }
    const vast = summariseVast(offers, gpu.vram_gb);
    const v = gpu.prices.vastai;
    if (!vast) missing.push([gpu.name, "Vast.ai"]);
    else if (isSuspicious(v.usd_per_hour, vast.price)) skipped.push([gpu.name, "Vast.ai", v.usd_per_hour, vast.price]);
    else {
      if (vast.price !== v.usd_per_hour) changes.push([gpu.name, "Vast.ai", v.usd_per_hour, vast.price]);
      Object.assign(v, { usd_per_hour: vast.price, basis: vastBasis(vast.count), checked: today, verified: true });
    }
  }
  if (vastErrors === data.gpus.length) throw new Error("Vast.ai: every request failed; is the API down?");

  // Summary (also used as the commit message and the Action's run summary).
  const fmt = (n) => (n === null ? "—" : `$${n.toFixed(n < 1 ? 3 : 2)}`);
  const pct = (a, b) => (a ? ` (${b > a ? "+" : ""}${Math.round(((b - a) / a) * 100)}%)` : "");
  const summary = [
    `Prices checked on ${today}: RunPod Secure Cloud list prices and Vast.ai medians of live single-GPU on-demand offers.`,
    "",
    changes.length
      ? `**${changes.length} price${changes.length === 1 ? "" : "s"} changed:**\n\n| GPU | Provider | Old | New |\n|---|---|---|---|\n${changes
          .map(([g, p, a, b]) => `| ${g} | ${p} | ${fmt(a)} | ${fmt(b)}${pct(a, b)} |`)
          .join("\n")}`
      : "No prices changed. Only the checked dates were updated.",
    skipped.length
      ? `\n⚠️ **Not applied, check by hand** (jumped too far): ${skipped.map(([g, p, a, b]) => `${g} on ${p} ${fmt(a)} → ${fmt(b)}`).join(", ")}.`
      : "",
    missing.length ? `\nNo listing found this time, so the old price was kept: ${missing.map(([g, p]) => `${g} (${p})`).join(", ")}.` : "",
  ].join("\n");

  console.log(summary);
  // Shows as a yellow warning on the GitHub Actions run.
  if (skipped.length && process.env.GITHUB_ACTIONS) console.log(`::warning::${skipped.length} price(s) not applied; see the run summary.`);
  if (summaryFile) writeFileSync(summaryFile, summary + "\n");
  if (!dryRun) writeFileSync(GPUS_FILE, JSON.stringify(data, null, 2) + "\n");
}

// Run only when executed directly (tests import the helpers above).
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  main().catch((err) => {
    console.error(`Price update failed: ${err.message}`);
    process.exit(1);
  });
}
