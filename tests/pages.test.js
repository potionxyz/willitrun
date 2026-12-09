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
  } finally {
    rmSync(out, { recursive: true, force: true });
  }
});
