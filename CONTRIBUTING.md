# Contributing

Thanks for helping! The most useful contributions are **data**: new models, new GPUs, corrected numbers and updated prices. You don't need to touch any code for those.

## The golden rule: no made-up numbers

Every number needs a source. If you're not sure about a value, you can still add it, but set `"verified": false` and explain in `notes` which values are uncertain. An honest "unverified" is much better than a confident wrong number.

## What counts as a source

**Good (primary) sources**
- Model `config.json` files on Hugging Face (layers, heads, hidden size)
- Official model cards, papers (arXiv) and the developer's GitHub README
- Manufacturer spec sheets and datasheets (NVIDIA, AMD), and architecture whitepapers
- The provider's own pricing page, for rental prices

**Okay as a fallback (mark `verified: false`)**
- Well-known third-party spec databases (e.g. TechPowerUp)
- File sizes of official weight files (size ÷ bytes per parameter gives a parameter count)

**Not good enough on their own**
- Forum posts, Reddit, blog posts or AI chatbot answers

## Adding a model (`data/models.json`)

Copy a similar entry and change it.

| Field | Meaning |
|---|---|
| `id` | Unique, lowercase, hyphens (e.g. `wan21-t2v-14b`) |
| `name` | Display name |
| `type` | `image`, `video` or `llm` |
| `params_b` | Main model parameters in billions |
| `components` | Extra parts: `name`, `role` (`text_encoder`, `vae` or `other`), `params_b`, `default_precision` (`fp16`, `fp8`, `q8`, `q4`) |
| `diffusion` | Image/video only: `hidden_size`, `vae_downscale` (usually 8), `patch_size` (usually 2), `temporal_compression` (video, usually 4, else `null`), `default_resolution` `[w, h]`, `default_frames` (video) |
| `llm` | LLM only: `layers`, `kv_heads`, `head_dim`, `max_context`, `default_context` |
| `source` | Link to where the numbers came from |
| `verified` | `true` only if every number was checked against the source |
| `notes` | Which values are unverified, and anything unusual |
| `checked` | Date you last checked the numbers (`YYYY-MM-DD`). The sitemap uses it, so update it when you change a model |

Where to find LLM values in `config.json`:
- `layers` = `num_hidden_layers`
- `kv_heads` = `num_key_value_heads` (if missing, use `num_attention_heads`)
- `head_dim` = `head_dim` (if missing, `hidden_size / num_attention_heads`)

## Adding a GPU (`data/gpus.json`)

| Field | Meaning |
|---|---|
| `id`, `name` | Unique id and display name |
| `vram_gb` | VRAM as advertised |
| `bandwidth_gbps` | Memory bandwidth in GB/s |
| `fp16_tflops` | Dense FP16/BF16 tensor TFLOPS **with FP32 accumulate, without sparsity**. Spec sheets often quote the sparse figure, which is 2× too high. GeForce cards run FP32 accumulate at half the FP16-accumulate rate. |
| `prices` | One object per provider (`runpod`, `vastai`): `usd_per_hour` (or `null` if not offered), `tier` (optional), `source`, `checked` (`YYYY-MM-DD`), `verified` |
| `source`, `verified`, `notes` | As for models |

## Updating prices

Prices are updated automatically every Monday: [`scripts/update-prices.js`](scripts/update-prices.js) fetches them and a GitHub Action commits them after the tests pass. To add a GPU, also add its provider names to `PROVIDER_IDS` in that script (a test checks this). You can still fix a price by hand. Change `usd_per_hour`, set `checked` to today's date, and set `verified` to `true` if you read the price yourself. Always use the on-demand price for a single GPU.

- **RunPod:** the Secure Cloud price from https://www.runpod.io/pricing. Put `"tier": "Secure Cloud"`.
- **Vast.ai** is a marketplace, so there's no single list price. Use the **median** of live on-demand, single-GPU offers with the right VRAM. Ignore 8 GB versions of 12/16 GB cards, modified 48 GB 4090s and 40 GB A100s. The public offers API is `https://console.vast.ai/api/v0/bundles/?q={"gpu_name":{"eq":"RTX 4090"},"num_gpus":{"eq":1},"rentable":{"eq":true},"type":"on-demand","limit":500}`; take the median of `dph_total`. Record the sample size in `basis`, e.g. `"basis": "median of 56 live offers"`.

## Before opening a pull request

```bash
node --test                    # maths tests, data checks, and a full page-generation run
python3 -m http.server 8000    # then open http://localhost:8000 and try your entry
```

Say in the pull request description where your numbers came from.

You don't need to touch the generated pages. When your change is merged, GitHub Actions rebuilds `/models/`, `/gpus/` and `/can-i-run/` from the data automatically. To preview them locally, run `node scripts/generate-pages.js`, then `python3 -m http.server 8000 -d _site`.

## Code changes

Code changes are welcome too. Please keep it dependency-free with no build step, keep the maths in `src/estimate.js` (pure functions), and add a test for any formula you change. If you're changing an approximation constant, include the real-world measurements you calibrated it against.
