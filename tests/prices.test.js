// Tests for scripts/update-prices.js: parsing and maths only, no network.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { PROVIDER_IDS, isSuspicious, median, parseRunpod, summariseVast, vastBasis } from "../scripts/update-prices.js";

const { gpus } = JSON.parse(readFileSync(new URL("../data/gpus.json", import.meta.url)));

test("every GPU has provider ids for the price updater", () => {
  for (const g of gpus) {
    const ids = PROVIDER_IDS[g.id];
    assert.ok(ids, `add "${g.id}" to PROVIDER_IDS in scripts/update-prices.js`);
    assert.ok(Array.isArray(ids.vastai) && ids.vastai.length, `${g.id}: vastai names`);
    // A GPU with a RunPod price must have a RunPod id, or the price would never update.
    if (g.prices.runpod.usd_per_hour !== null) assert.ok(ids.runpod, `${g.id}: runpod id`);
  }
  assert.equal(Object.keys(PROVIDER_IDS).length, gpus.length, "PROVIDER_IDS has ids for GPUs that aren't in the data");
});

test("median of odd and even lists", () => {
  assert.equal(median([3, 1, 2]), 2);
  assert.equal(median([4, 1, 3, 2]), 2.5);
});

test("RunPod: reads Secure Cloud prices from the pricing page's JSON-LD", () => {
  const product = (id, community, secure) => ({
    "@type": "Product",
    "@id": `https://www.runpod.io/pricing/#gpu-${id}`,
    offers: {
      "@type": "AggregateOffer",
      offers: [
        { "@type": "Offer", name: "Community Cloud", price: community },
        { "@type": "Offer", name: "Secure Cloud", price: secure },
      ],
    },
  });
  const html = `<html><script type="application/ld+json">{"@type":"Organization"}</script>
    <script type="application/ld+json">${JSON.stringify({
      "@context": "https://schema.org",
      "@graph": [{ "@type": "OfferCatalog", itemListElement: [product("rtx-4090", "0.34", "0.89"), product("h100-sxm", "2.69", "4.39")] }],
    })}</script><script type="application/ld+json">{not json</script></html>`;
  assert.deepEqual(parseRunpod(html), { "rtx-4090": 0.89, "h100-sxm": 4.39 });
});

test("Vast.ai: median of offers with the right VRAM only", () => {
  const offer = (gb, price) => ({ gpu_ram: gb * 1024, dph_total: price });
  // A 48 GB card listed as 45 GB counts; a 40 GB A100 doesn't count as 80 GB.
  assert.deepEqual(summariseVast([offer(45, 0.6), offer(48, 0.8), offer(48, 0.7)], 48), { price: 0.7, count: 3 });
  assert.deepEqual(summariseVast([offer(40, 0.5), offer(80, 1.2)], 80), { price: 1.2, count: 1 });
  assert.equal(summariseVast([offer(8, 0.1)], 16), null);
  assert.equal(vastBasis(1), "only 1 live offer");
  assert.equal(vastBasis(12), "median of 12 live offers");
});

test("prices that jump too far aren't applied automatically", () => {
  assert.equal(isSuspicious(3.31, 1.98), false); // -40%: a real market move
  assert.equal(isSuspicious(0.5, 1.5), true); // 3x
  assert.equal(isSuspicious(1.0, 0.3), true); // -70%
  assert.equal(isSuspicious(null, 0.5), false); // newly listed
});
