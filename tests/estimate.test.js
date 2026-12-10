// Run with: node --test
// Uses only Node's built-in test runner — no dependencies.

import { test } from "node:test";
import assert from "node:assert/strict";
import {
  weightsGB,
  kvCacheGB,
  latentFrames,
  latentTokens,
  estimateVram,
  getVerdict,
  averagePrice,
  relativeSpeed,
  sortRows,
  OVERHEAD_GB,
} from "../src/estimate.js";

// Floating-point maths isn't exact, so compare to a few decimal places.
const close = (actual, expected, eps = 1e-6) =>
  assert.ok(Math.abs(actual - expected) < eps, `expected ${expected}, got ${actual}`);

// --- Small hand-made fixtures (independent of data/*.json) -----------------

const llama8b = {
  name: "Llama 3.1 8B",
  type: "llm",
  params_b: 8,
  components: [],
  llm: { layers: 32, kv_heads: 8, head_dim: 128 },
};

const flux = {
  name: "FLUX test",
  type: "image",
  params_b: 12,
  components: [
    { name: "T5", role: "text_encoder", params_b: 5, default_precision: "fp16" },
    { name: "VAE", role: "vae", params_b: 0.1, default_precision: "fp16" },
  ],
  diffusion: { hidden_size: 3072, vae_downscale: 8, patch_size: 2, temporal_compression: null },
};

const gpu = (vram_gb, extra = {}) => ({ name: `${vram_gb}GB`, vram_gb, bandwidth_gbps: 500, fp16_tflops: 50, ...extra });

// --- Weights ---------------------------------------------------------------

test("weights: FP16 is 2 bytes per parameter", () => {
  close(weightsGB(12, "fp16"), 24);
});

test("weights: Q4_0 is 18 bytes per 32 weights", () => {
  close(weightsGB(8, "q4"), 4.5); // 8 × 0.5625
  close(weightsGB(32, "q8"), 34); // 32 × 1.0625
});

test("weights: unknown precision throws", () => {
  assert.throws(() => weightsGB(1, "int3"));
});

// --- KV cache --------------------------------------------------------------

test("KV cache: Llama 3.1 8B at 8192 tokens is 2^30 bytes", () => {
  // 2 × 32 layers × 8 KV heads × 128 dims × 8192 tokens × 2 bytes = 1,073,741,824
  close(kvCacheGB(llama8b.llm, 8192), 1.073741824);
});

test("KV cache grows linearly with context", () => {
  close(kvCacheGB(llama8b.llm, 32768), 4 * kvCacheGB(llama8b.llm, 8192));
});

// --- Latent tokens -----------------------------------------------------------

test("latent frames: 81 frames with 4× temporal compression → 21", () => {
  assert.equal(latentFrames(81, 4), 21);
  assert.equal(latentFrames(1, 4), 1);
  assert.equal(latentFrames(81, null), 1); // image model
});

test("latent tokens: 1024×1024 image → 64×64 = 4096 tokens", () => {
  assert.equal(latentTokens(flux.diffusion, 1024, 1024, 1), 4096);
});

test("latent tokens: 832×480 × 81 frames video → 21 × 52 × 30", () => {
  const video = { ...flux.diffusion, temporal_compression: 4 };
  assert.equal(latentTokens(video, 832, 480, 81), 21 * 52 * 30);
});

// --- Full estimate -----------------------------------------------------------

test("LLM estimate = weights + KV cache + overhead", () => {
  const est = estimateVram(llama8b, { precision: "fp16", contextLength: 8192 });
  close(est.totalGB, 16 + 1.073741824 + OVERHEAD_GB);
});

test("text encoder precision override only affects text encoders", () => {
  const est = estimateVram(flux, {
    precision: "fp8",
    encoderPrecision: "fp8",
    width: 1024,
    height: 1024,
  });
  const t5 = est.items.find((i) => i.label.startsWith("T5"));
  const vae = est.items.find((i) => i.label.startsWith("VAE"));
  close(t5.gb, 5); // 5B × 1 byte (overridden to FP8)
  close(vae.gb, 0.2); // 0.1B × 2 bytes (VAE stays FP16)
});

test("unloading the text encoder removes it from the peak", () => {
  const base = { precision: "fp16", encoderPrecision: "default", width: 1024, height: 1024 };
  const loaded = estimateVram(flux, { ...base, unloadEncoder: false });
  const unloaded = estimateVram(flux, { ...base, unloadEncoder: true });
  close(loaded.totalGB - unloaded.totalGB, 10); // T5: 5B × 2 bytes
  const t5 = unloaded.items.find((i) => i.label.startsWith("T5"));
  assert.equal(t5.counted, false);
});

test("if the text encoder is bigger than the rest, it becomes the peak", () => {
  const bigEncoder = {
    ...flux,
    params_b: 1,
    components: [{ name: "Huge TE", role: "text_encoder", params_b: 20, default_precision: "fp16" }],
  };
  const est = estimateVram(bigEncoder, {
    precision: "fp16",
    encoderPrecision: "default",
    unloadEncoder: true,
    width: 512,
    height: 512,
  });
  close(est.totalGB, 40 + OVERHEAD_GB);
});

// --- Verdicts ----------------------------------------------------------------

test("verdict: fits, tight, won't fit", () => {
  const est = { totalGB: 10, minResidentGB: 4 };
  assert.equal(getVerdict(est, gpu(24)).status, "fits");
  assert.equal(getVerdict(est, gpu(10.5)).status, "tight"); // 0.5 / 10.5 ≈ 4.8% free
  assert.equal(getVerdict(est, gpu(8)).status, "wont-fit");
});

test("verdict: offload hint only when the minimum footprint fits", () => {
  const est = { totalGB: 20, minResidentGB: 6 };
  assert.equal(getVerdict(est, gpu(8)).offloadPossible, true);
  assert.equal(getVerdict(est, gpu(4)).offloadPossible, false);
  assert.equal(getVerdict(est, gpu(24)).offloadPossible, false); // already fits
});

// --- Speed and price ---------------------------------------------------------

test("LLM speed uses bandwidth and gives a tokens/s range", () => {
  const est = estimateVram(llama8b, { precision: "fp16", contextLength: 8192 });
  const s = relativeSpeed(llama8b, est, gpu(24, { bandwidth_gbps: 1000 }), gpu(12));
  close(s.ratio, 2);
  assert.equal(s.basis, "memory bandwidth");
  const [lo, hi] = s.tokensPerSecond;
  assert.ok(lo < hi);
  close(hi, (1000 / (16 + 1.073741824)) * 0.8);
});

test("diffusion speed uses FP16 TFLOPS", () => {
  const est = estimateVram(flux, { precision: "fp16", width: 1024, height: 1024 });
  const s = relativeSpeed(flux, est, gpu(24, { fp16_tflops: 150 }), gpu(12));
  close(s.ratio, 3);
  assert.equal(s.tokensPerSecond, null);
});

test("FP8 speed line: FP8 cards use FP8 TFLOPS, Ampere falls back to FP16", () => {
  const est = estimateVram(flux, { precision: "fp8", width: 1024, height: 1024 });
  const ref = gpu(12, { fp16_tflops: 50, fp8_tflops: 100 });
  const ada = relativeSpeed(flux, est, gpu(24, { fp16_tflops: 150, fp8_tflops: 300 }), ref, "fp8");
  close(ada.ratio, 3); // main figure stays FP16-based
  close(ada.fp8.ratio, 3);
  assert.equal(ada.fp8.supported, true);
  const ampere = relativeSpeed(flux, est, gpu(24, { fp16_tflops: 150, fp8_tflops: null }), ref, "fp8");
  close(ampere.fp8.ratio, 1.5);
  assert.equal(ampere.fp8.supported, false);
  assert.equal(relativeSpeed(flux, est, gpu(24, { fp16_tflops: 150 }), ref, "fp16").fp8, null);
});

test("average price ignores providers with no price", () => {
  close(averagePrice({ prices: { a: { usd_per_hour: 0.5 }, b: { usd_per_hour: 0.3 } } }), 0.4);
  close(averagePrice({ prices: { a: { usd_per_hour: 0.5 }, b: { usd_per_hour: null } } }), 0.5);
  assert.equal(averagePrice({ prices: {} }), null);
  assert.equal(averagePrice({}), null);
});

test("sorting by price puts cards with no price last", () => {
  const rows = [
    { pricePerHour: null, verdict: {}, speed: {} },
    { pricePerHour: 2, verdict: {}, speed: {} },
    { pricePerHour: 0.5, verdict: {}, speed: {} },
  ];
  assert.deepEqual(sortRows(rows, "price").map((r) => r.pricePerHour), [0.5, 2, null]);
});
