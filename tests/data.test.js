// Checks that data/*.json is well-formed, so a broken pull request fails
// `node --test` instead of breaking the live site.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { BYTES_PER_PARAM } from "../src/estimate.js";

const load = (file) => JSON.parse(readFileSync(new URL(`../data/${file}`, import.meta.url)));
const { models } = load("models.json");
const { gpus, reference_gpu } = load("gpus.json");

const isPositive = (n) => typeof n === "number" && n > 0;
const isDate = (s) => /^\d{4}-\d{2}-\d{2}$/.test(s);

test("model and GPU ids are unique", () => {
  for (const list of [models, gpus]) {
    const ids = list.map((x) => x.id);
    assert.equal(new Set(ids).size, ids.length);
  }
});

test("every model has the fields the calculator needs", () => {
  for (const m of models) {
    const where = `model "${m.id}"`;
    assert.ok(["image", "video", "llm"].includes(m.type), `${where}: bad type`);
    assert.ok(isPositive(m.params_b), `${where}: params_b`);
    assert.ok(typeof m.source === "string" && m.source.startsWith("http"), `${where}: source`);
    assert.equal(typeof m.verified, "boolean", `${where}: verified`);

    for (const c of m.components) {
      assert.ok(isPositive(c.params_b), `${where}: component ${c.name} params_b`);
      assert.ok(c.default_precision in BYTES_PER_PARAM, `${where}: component ${c.name} precision`);
      assert.ok(["text_encoder", "vae", "other"].includes(c.role), `${where}: component ${c.name} role`);
    }

    if (m.type === "llm") {
      for (const k of ["layers", "kv_heads", "head_dim", "max_context", "default_context"]) {
        assert.ok(isPositive(m.llm?.[k]), `${where}: llm.${k}`);
      }
    } else {
      for (const k of ["hidden_size", "vae_downscale", "patch_size"]) {
        assert.ok(isPositive(m.diffusion?.[k]), `${where}: diffusion.${k}`);
      }
      assert.equal(m.diffusion.default_resolution.length, 2, `${where}: default_resolution`);
      if (m.type === "video") {
        assert.ok(isPositive(m.diffusion.temporal_compression), `${where}: temporal_compression`);
        assert.ok(isPositive(m.diffusion.default_frames), `${where}: default_frames`);
      }
    }
  }
});

test("every GPU has specs and dated prices", () => {
  for (const g of gpus) {
    const where = `gpu "${g.id}"`;
    for (const k of ["vram_gb", "bandwidth_gbps", "fp16_tflops"]) {
      assert.ok(isPositive(g[k]), `${where}: ${k}`);
    }
    assert.ok(g.fp8_tflops === null || (isPositive(g.fp8_tflops) && g.fp8_tflops >= g.fp16_tflops), `${where}: fp8_tflops (null or >= fp16_tflops)`);
    for (const [provider, p] of Object.entries(g.prices)) {
      assert.ok(p.usd_per_hour === null || isPositive(p.usd_per_hour), `${where}: ${provider} price`);
      assert.ok(isDate(p.checked), `${where}: ${provider} checked date must be YYYY-MM-DD`);
      assert.equal(typeof p.verified, "boolean", `${where}: ${provider} verified`);
    }
  }
});

test("reference GPU exists", () => {
  assert.ok(gpus.some((g) => g.id === reference_gpu));
});

test("links in index.html only use model and GPU ids that exist", () => {
  // The FAQ links to preset setups like ?model=flux1-dev&gpu=rtx-4070.
  // If an id is renamed in the data, this catches the broken link.
  const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  for (const [, id] of html.matchAll(/[?&](?:amp;)?model=([\w-]+)/g)) {
    assert.ok(models.some((m) => m.id === id), `index.html links to unknown model "${id}"`);
  }
  for (const [, id] of html.matchAll(/[?&](?:amp;)?gpu=([\w-]+)/g)) {
    assert.ok(gpus.some((g) => g.id === id), `index.html links to unknown GPU "${id}"`);
  }
  // Links to generated pages, e.g. can-i-run/flux1-dev/rtx-4070/
  for (const [, m, g] of html.matchAll(/can-i-run\/([\w-]+)\/([\w-]+)\//g)) {
    assert.ok(models.some((x) => x.id === m) && gpus.some((x) => x.id === g), `index.html links to unknown page can-i-run/${m}/${g}/`);
  }
});
