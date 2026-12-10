// Runs the page generator into a temporary folder and checks the result.

import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, existsSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const load = (file) => JSON.parse(readFileSync(new URL(`../data/${file}`, import.meta.url)));
const { models } = load("models.json");
const { gpus } = load("gpus.json");

test("generator writes every page and a matching sitemap", () => {
  const out = mkdtempSync(join(tmpdir(), "willitrun-"));
  try {
    const script = new URL("../scripts/generate-pages.js", import.meta.url).pathname;
    execFileSync(process.execPath, [script, out]);

    const expected = [
      "models/",
      "gpus/",
      "best-for/",
      ...[...new Set(gpus.map((g) => g.vram_gb))].map((v) => `best-for/${v}gb/`),
      ...models.map((m) => `models/${m.id}/`),
      ...gpus.map((g) => `gpus/${g.id}/`),
      ...models.flatMap((m) => gpus.map((g) => `can-i-run/${m.id}/${g.id}/`)),
    ];
    for (const path of expected) {
      assert.ok(existsSync(join(out, path, "index.html")), `missing ${path}`);
    }

    const sitemap = readFileSync(join(out, "sitemap.xml"), "utf8");
    assert.equal(sitemap.match(/<loc>/g).length, expected.length + 1); // + home page

    // Spot-check one page has a real answer, not template leftovers.
    const html = readFileSync(join(out, "can-i-run", models[0].id, gpus[0].id, "index.html"), "utf8");
    assert.match(html, /<h1>Can I run /);
    assert.doesNotMatch(html, /undefined|NaN|REL/);
    assert.match(html, /"@type":"FAQPage"/);

    // "Best for N GB" page and the homepage FAQ structured data.
    const bestFor = readFileSync(join(out, "best-for", "12gb", "index.html"), "utf8");
    assert.match(bestFor, /<h1>Which AI models run on 12 GB of VRAM\?<\/h1>/);
    assert.doesNotMatch(bestFor, /undefined|NaN/);
    const home = readFileSync(join(out, "index.html"), "utf8");
    const faq = [...home.matchAll(/<script type="application\/ld\+json">(.*?)<\/script>/g)]
      .map((m) => JSON.parse(m[1]))
      .find((d) => d["@type"] === "FAQPage");
    assert.ok(faq.mainEntity.length >= 5 && faq.mainEntity.every((q) => q.name && q.acceptedAnswer.text));
  } finally {
    rmSync(out, { recursive: true, force: true });
  }
});
