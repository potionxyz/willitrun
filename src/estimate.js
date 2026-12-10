// estimate.js — pure calculation functions for willitrun.
//
// Nothing in this file touches the DOM or the network. Every function takes
// plain objects (shaped like the entries in data/models.json and
// data/gpus.json) and returns plain objects, so it can be tested with
// `node --test` and reused anywhere.
//
// Units: model sizes are in billions of parameters ("params_b"), memory is in
// GB where 1 GB = 1e9 bytes (the same unit GPU makers use for VRAM).
//
// EVERYTHING HERE IS AN ESTIMATE. The weights maths is solid; the activation
// maths for image/video models is a rough rule of thumb (see the constants).

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/**
 * Bytes needed to store one parameter at each precision.
 *
 * Q8 and Q4 are the GGUF block formats Q8_0 and Q4_0. Each block holds 32
 * weights plus one FP16 scale (2 bytes) shared by the block:
 *   Q8_0: 32 weights × 1 byte   + 2 bytes = 34 bytes per 32 weights → 1.0625
 *   Q4_0: 32 weights × 0.5 byte + 2 bytes = 18 bytes per 32 weights → 0.5625
 * Other quant types (Q4_K_M etc.) differ slightly, so treat these as typical.
 */
export const BYTES_PER_PARAM = {
  fp16: 2,
  fp8: 1,
  q8: 34 / 32,
  q4: 18 / 32,
};

export const PRECISION_LABELS = {
  fp16: "FP16 / BF16",
  fp8: "FP8",
  q8: "Q8 (GGUF)",
  q4: "Q4 (GGUF)",
};

/** The KV cache is usually stored in FP16 regardless of weight precision. */
export const KV_BYTES_PER_VALUE = 2;

/** CUDA context + framework (PyTorch / llama.cpp) + small buffers. Approximate. */
export const OVERHEAD_GB = 0.8;

/** Below this fraction of free VRAM we call the result "Tight". */
export const TIGHT_HEADROOM_FRACTION = 0.1;

/**
 * APPROXIMATION. Activation memory for a diffusion transformer during one
 * denoising step, in bytes per (latent token × hidden dimension).
 *
 * With memory-efficient attention (SDPA / FlashAttention) memory grows
 * linearly with token count. During inference only one block's intermediate
 * tensors are alive at a time: the hidden state, Q/K/V, the MLP's wider
 * hidden layer and a few temporaries. That is roughly 8 FP16 tensors the size
 * of the hidden state → 8 × 2 bytes = 16.
 *
 * Loosely calibrated so that e.g. Wan 2.1 14B (FP8) at 1280×720, 81 frames
 * lands just under 24 GB when the text encoder is unloaded, which matches
 * common reports from RTX 4090 users. Expect ±50% error.
 */
export const ACTIVATION_BYTES_PER_TOKEN_DIM = 16;

/**
 * APPROXIMATION. Peak memory for the VAE decoder, in bytes per output pixel.
 * VAE decoders run convolutions at full resolution with many channels, which
 * is why decoding a big image can briefly use more memory than denoising it.
 * ~1500 bytes/pixel gives ~1.6 GB for a 1024×1024 image.
 */
export const VAE_DECODE_BYTES_PER_PIXEL = 1500;

/**
 * APPROXIMATION. Video VAEs decode a few frames at a time (causal/chunked
 * decoding), so peak memory scales with a small chunk, not the whole clip.
 */
export const VIDEO_VAE_FRAMES_IN_MEMORY = 4;

/**
 * When something doesn't fit, frameworks can keep part of the weights in
 * system RAM and stream them in (ComfyUI "lowvram", llama.cpp partial GPU
 * offload). We assume at least this fraction of the main model's weights must
 * stay on the GPU for that to be practical.
 */
export const OFFLOAD_MIN_RESIDENT_FRACTION = 0.25;

/** LLM token generation reaches roughly 50–80% of theoretical bandwidth. */
export const LLM_BANDWIDTH_EFFICIENCY = [0.5, 0.8];

/** Relative speed is shown as a range: ratio × these factors. */
export const SPEED_RANGE_FACTORS = [0.75, 1.25];

// ---------------------------------------------------------------------------
// Building blocks
// ---------------------------------------------------------------------------

/**
 * Memory for weights: parameters × bytes per parameter.
 * Because params are in billions and 1 GB = 1e9 bytes, the 1e9s cancel:
 *   (params_b × 1e9) × bytes / 1e9 = params_b × bytes.
 */
export function weightsGB(paramsB, precision) {
  const bytes = BYTES_PER_PARAM[precision];
  if (bytes === undefined) throw new Error(`Unknown precision: ${precision}`);
  return paramsB * bytes;
}

/**
 * LLM KV cache. For every layer and every token in the context, the model
 * stores one Key vector and one Value vector per KV head:
 *   2 (K and V) × layers × kv_heads × head_dim × context × bytes per value
 * Models with grouped-query attention (GQA) have fewer KV heads than query
 * heads, which is why using kv_heads (not attention heads) matters here.
 */
export function kvCacheGB(llm, contextLength) {
  const bytes =
    2 * llm.layers * llm.kv_heads * llm.head_dim * contextLength * KV_BYTES_PER_VALUE;
  return bytes / 1e9;
}

/**
 * Number of latent frames after the video VAE compresses time. Causal video
 * VAEs (Wan, HunyuanVideo) keep the first frame and then compress each group
 * of `temporal_compression` frames into one: 81 frames → 1 + 80/4 = 21.
 */
export function latentFrames(frames, temporalCompression) {
  if (!temporalCompression || !frames) return 1;
  return Math.floor((frames - 1) / temporalCompression) + 1;
}

/**
 * Number of tokens the diffusion transformer works on. The VAE shrinks each
 * side by `vae_downscale` (usually 8), then the transformer groups
 * patch_size × patch_size latent pixels into one token (usually 2×2).
 * Example: 1024×1024 → 128×128 latent → 64×64 = 4096 tokens.
 */
export function latentTokens(diffusion, width, height, frames) {
  const step = diffusion.vae_downscale * diffusion.patch_size;
  const perFrame = Math.ceil(width / step) * Math.ceil(height / step);
  return perFrame * latentFrames(frames, diffusion.temporal_compression);
}

/** APPROXIMATION: activation memory while denoising (see constant above). */
export function denoiseActivationsGB(diffusion, width, height, frames) {
  const tokens = latentTokens(diffusion, width, height, frames);
  return (tokens * diffusion.hidden_size * ACTIVATION_BYTES_PER_TOKEN_DIM) / 1e9;
}

/** APPROXIMATION: peak VAE decode memory (see constants above). */
export function vaeDecodeGB(width, height, isVideo) {
  const framesInMemory = isVideo ? VIDEO_VAE_FRAMES_IN_MEMORY : 1;
  return (width * height * framesInMemory * VAE_DECODE_BYTES_PER_PIXEL) / 1e9;
}

/** Average hourly price over the providers that list one, or null. */
export function averagePrice(gpu) {
  const prices = Object.values(gpu.prices ?? {})
    .map((p) => p?.usd_per_hour)
    .filter((p) => typeof p === "number");
  if (prices.length === 0) return null;
  return prices.reduce((a, b) => a + b, 0) / prices.length;
}

// ---------------------------------------------------------------------------
// Main estimate
// ---------------------------------------------------------------------------

/**
 * Estimate peak VRAM for a model with the given settings.
 *
 * settings = {
 *   precision: "fp16" | "fp8" | "q8" | "q4",   // main model
 *   encoderPrecision: "default" | precision,   // text encoders
 *   unloadEncoder: boolean,  // free text encoders before denoising (ComfyUI does this when short of VRAM)
 *   width, height, frames,   // image/video
 *   contextLength,           // LLM
 * }
 *
 * Returns { items, totalGB, minResidentGB } where items is the breakdown.
 * Each item has `counted: false` if it isn't part of the peak (e.g. a text
 * encoder that was unloaded before the bigger denoising stage).
 */
export function estimateVram(model, settings) {
  const items = [];

  // 1. Main model weights.
  const mainGB = weightsGB(model.params_b, settings.precision);
  items.push({ kind: "weights", label: `${model.name} weights`, gb: mainGB, stage: "main" });

  // 2. Extra components. Text encoders can use their own precision; the VAE
  //    and anything else stays at its default (it's small anyway).
  for (const c of model.components ?? []) {
    const isEncoder = c.role === "text_encoder";
    const precision =
      isEncoder && settings.encoderPrecision && settings.encoderPrecision !== "default"
        ? settings.encoderPrecision
        : c.default_precision;
    items.push({
      kind: "component",
      label: `${c.name} (${PRECISION_LABELS[precision]})`,
      gb: weightsGB(c.params_b, precision),
      stage: isEncoder ? "encoder" : "main",
    });
  }

  // 3. Working memory: KV cache for LLMs, activations for image/video.
  let workingGB = 0;
  if (model.type === "llm") {
    workingGB = kvCacheGB(model.llm, settings.contextLength);
    items.push({
      kind: "activations",
      label: `KV cache (${settings.contextLength.toLocaleString("en-GB")} tokens, FP16)`,
      gb: workingGB,
      stage: "main",
    });
  } else {
    const isVideo = model.type === "video";
    const frames = isVideo ? settings.frames : 1;
    const denoise = denoiseActivationsGB(model.diffusion, settings.width, settings.height, frames);
    const decode = vaeDecodeGB(settings.width, settings.height, isVideo);
    // Denoising and VAE decoding happen one after the other, so only the
    // larger of the two counts towards the peak.
    workingGB = Math.max(denoise, decode);
    items.push({
      kind: "activations",
      label: denoise >= decode ? "Activations (denoising)" : "Activations (VAE decode peak)",
      gb: workingGB,
      stage: "main",
    });
  }

  // 4. Peak memory. If text encoders are unloaded before denoising, the peak
  //    is whichever stage is bigger: "encoders" or "everything else".
  const sumStage = (stage) =>
    items.filter((i) => i.stage === stage).reduce((s, i) => s + i.gb, 0);
  const encoderGB = sumStage("encoder");
  const mainStageGB = sumStage("main");

  let peakGB;
  if (settings.unloadEncoder && encoderGB > 0) {
    const encoderIsPeak = encoderGB > mainStageGB;
    peakGB = Math.max(encoderGB, mainStageGB);
    for (const i of items) i.counted = (i.stage === "encoder") === encoderIsPeak;
  } else {
    peakGB = encoderGB + mainStageGB;
    for (const i of items) i.counted = true;
  }

  items.push({ kind: "overhead", label: "CUDA / framework overhead", gb: OVERHEAD_GB, stage: "fixed", counted: true });

  // Smallest footprint if we offload weights to system RAM: overhead,
  // working memory, and a minimum slice of the main weights.
  const minResidentGB = OVERHEAD_GB + workingGB + mainGB * OFFLOAD_MIN_RESIDENT_FRACTION;

  return { items, totalGB: peakGB + OVERHEAD_GB, minResidentGB };
}

/**
 * Turn an estimate into a verdict for one GPU.
 *   needed > VRAM              → "wont-fit" (with an offload hint if plausible)
 *   free VRAM < 10% of VRAM    → "tight"
 *   otherwise                  → "fits"
 */
export function getVerdict(estimate, gpu) {
  const headroomGB = gpu.vram_gb - estimate.totalGB;
  const headroomFraction = headroomGB / gpu.vram_gb;
  let status;
  if (headroomGB < 0) status = "wont-fit";
  else if (headroomFraction < TIGHT_HEADROOM_FRACTION) status = "tight";
  else status = "fits";
  const offloadPossible = status === "wont-fit" && estimate.minResidentGB <= gpu.vram_gb;
  return { status, headroomGB, headroomFraction, offloadPossible };
}

/**
 * Rough relative speed vs a reference GPU (the RTX 4070 in the app).
 *
 * - LLMs: generating each token means reading every weight (and the KV cache)
 *   from VRAM once, so speed is limited by memory bandwidth:
 *     tokens/s ≈ bandwidth (GB/s) / bytes read per token (GB) × efficiency
 * - Image/video: diffusion does lots of maths per weight, so it's limited by
 *   compute instead; we compare theoretical FP16 tensor TFLOPS.
 *
 * Returns ranges, never single numbers, because real speed depends heavily on
 * software, attention kernels, FP8 support, drivers and more.
 */
export function relativeSpeed(model, estimate, gpu, refGpu, precision = null) {
  const usesBandwidth = model.type === "llm";
  const ratio = usesBandwidth
    ? gpu.bandwidth_gbps / refGpu.bandwidth_gbps
    : gpu.fp16_tflops / refGpu.fp16_tflops;

  const result = {
    basis: usesBandwidth ? "memory bandwidth" : "FP16 compute",
    ratio,
    ratioRange: SPEED_RANGE_FACTORS.map((f) => ratio * f),
    rating: speedRating(ratio),
    tokensPerSecond: null,
    fp8: null,
  };

  // FP8 models on image/video: by default most tools upcast FP8 weights to
  // FP16 for the maths, so the main figure stays FP16-based. If the software
  // does use FP8 tensor maths (e.g. ComfyUI --fast), cards with FP8 support
  // roughly double; Ampere cards (fp8_tflops null) can't, so they fall back to
  // FP16 speed. Compared against the reference GPU also using FP8.
  if (!usesBandwidth && precision === "fp8" && refGpu.fp8_tflops) {
    const r = (gpu.fp8_tflops ?? gpu.fp16_tflops) / refGpu.fp8_tflops;
    result.fp8 = { supported: gpu.fp8_tflops != null, ratio: r, ratioRange: SPEED_RANGE_FACTORS.map((f) => r * f) };
  }

  if (usesBandwidth) {
    // Bytes read per generated token ≈ all weights + the KV cache.
    const readGB = estimate.items
      .filter((i) => i.kind !== "overhead")
      .reduce((s, i) => s + i.gb, 0);
    result.tokensPerSecond = LLM_BANDWIDTH_EFFICIENCY.map((e) => (gpu.bandwidth_gbps / readGB) * e);
  }
  return result;
}

/** 1–5 rating from a speed ratio (1 = the reference GPU → rating 3). */
export function speedRating(ratio) {
  if (ratio < 0.5) return 1;
  if (ratio < 1) return 2;
  if (ratio < 2) return 3;
  if (ratio < 4) return 4;
  return 5;
}

/** Evaluate every GPU for one model + settings. Used for the comparison table. */
export function evaluateAll(model, settings, gpus, refGpu) {
  const estimate = estimateVram(model, settings);
  return gpus.map((gpu) => ({
    gpu,
    verdict: getVerdict(estimate, gpu),
    speed: relativeSpeed(model, estimate, gpu, refGpu, settings.precision),
    pricePerHour: averagePrice(gpu),
  }));
}

/** Sort comparison rows. key: "headroom" | "speed" | "price". */
export function sortRows(rows, key) {
  const copy = [...rows];
  const byKey = {
    headroom: (a, b) => b.verdict.headroomGB - a.verdict.headroomGB,
    speed: (a, b) => b.speed.ratio - a.speed.ratio,
    // Cards with no rental price go to the bottom.
    price: (a, b) => (a.pricePerHour ?? Infinity) - (b.pricePerHour ?? Infinity),
  }[key];
  return copy.sort(byKey);
}
