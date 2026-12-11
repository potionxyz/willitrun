# willitrun

**Will this AI model run on my GPU?** A small web tool that estimates how much VRAM an image, video or LLM model needs, whether it fits on a given GPU, roughly how fast it will be, and what it costs to rent a GPU that can run it.

**Live demo:** https://potionxyz.github.io/willitrun/

![willitrun homepage: "Will this AI model run on my GPU?"](docs/screenshot.png)

![The calculator: SDXL at FP16 on an RTX 4070 fits, with a VRAM bar, a breakdown by component, a speed estimate and the rental cost](docs/calculator.png)

## Features

- Image (SDXL, FLUX.1, FLUX.2 [dev] and [klein], SD 3.5, Z-Image Turbo, Qwen-Image 2.1), video (Wan 2.1, Wan 2.2 14B and 5B, HunyuanVideo, HunyuanVideo 1.5, LTX-2.3) and LLM (Llama 3, Qwen2.5, Qwen3) models
- 26 GPUs: 8–32 GB GeForce cards from the RTX 30, 40 and 50 series, plus rental cards from the L4 and A40 up to the H200 and RTX PRO 6000 (96 GB)
- FP16/BF16, FP8, Q8 and Q4 precision, with a separate setting for the text encoder
- Resolution and frame count for image/video; context length for LLMs
- A VRAM bar that shows where the memory goes: weights, text encoders, VAE, activations / KV cache, overhead
- A verdict (**Fits**, **Tight**, **Won't fit**) plus a hint when CPU offloading might still work
- A rough relative speed rating
- Rental prices from RunPod and Vast.ai, averaged, each with a "last checked" date and updated automatically every week
- A table of every GPU that can run your setup, sortable by headroom, speed or price
- Shareable links (your settings are saved in the URL), dark mode, works on mobile
- A static page for every model, every GPU and every model + GPU pair (e.g. [Can I run FLUX.1 on an RTX 4070?](https://potionxyz.github.io/willitrun/can-i-run/flux1-dev/rtx-4070/)), generated from the data
- No framework, no backend; the calculator itself needs no build step

## Why I built this

I run open-source image and video models in ComfyUI. My PC has an RTX 4070 with 12 GB of VRAM, which is fine for image models but not enough for most video models, so I rent GPUs on RunPod for those. Every time, I worked out by hand whether a model would fit, how fast it would be, and whether a bigger GPU was worth the extra cost per hour. I'd already built a hackathon agent that picked rental GPUs by VRAM, speed and price, so I knew the decision well.

Most VRAM calculators only cover LLMs. Very few handle image and video models, with their text encoders, VAEs, resolutions and frame counts, and almost none compare rental prices. This tool is my attempt to fill that gap.

## Privacy

The site counts visits with [GoatCounter](https://www.goatcounter.com), which uses no cookies and stores no personal data. It also counts a few anonymous events: which model, precision and GPU are picked in the calculator, table sorting, and clicks on the feedback links. That shows which models and GPUs people care about, so they get improved first. There's no other tracking.

## Running it locally

The page loads its data with `fetch()`, which browsers block for files opened straight from disk. Start any static server in the project folder instead:

```bash
python3 -m http.server 8000
# then open http://localhost:8000
```

That serves the calculator. To also preview the generated model/GPU pages:

```bash
node scripts/generate-pages.js          # writes everything to _site/
python3 -m http.server 8000 -d _site
```

## Deployment

Every push to `main` runs [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml). It runs the tests, generates the pages and publishes `_site/` to GitHub Pages. If a test fails, nothing is deployed. You never need to run the generator by hand or commit its output (`_site/` is git-ignored).

### Why generate pages?

People search for exact questions like *"can I run Wan 2.1 on an RTX 3060"* or *"FLUX VRAM requirements"*. A calculator that fills itself in with JavaScript can't answer those in a way search engines can read. So [`scripts/generate-pages.js`](scripts/generate-pages.js) writes a plain HTML page for each question, using the same `estimate.js` maths:

- `/models/<model>/`: VRAM by precision, and which GPUs can run it
- `/gpus/<gpu>/`: which models fit, plus rental prices
- `/can-i-run/<model>/<gpu>/`: a direct answer, a breakdown, speed, price and alternatives
- `/best-for/<N>gb/`: which models run on a given amount of VRAM, at the best precision that fits
- `/sitemap.xml`: every URL, for search engines

The pages assume each model's default resolution, frame count or context length, with text encoders at the same precision as the model and unloaded before generating. Each page links into the calculator with those settings pre-filled.

## Running the tests

Needs Node.js 18 or newer. There are no dependencies to install.

```bash
node --test
```

`tests/estimate.test.js` checks the maths against hand-calculated cases. `tests/data.test.js` checks that every entry in `data/*.json` has the fields it needs and that links in `index.html` point at real models and GPUs. `tests/pages.test.js` runs the page generator and checks every page and the sitemap.

## How the estimate works

All the maths is in [`src/estimate.js`](src/estimate.js), which has no UI code and is commented line by line. 1 GB = 10⁹ bytes.

### 1. Weights

```
weights (GB) = parameters (billions) × bytes per parameter
```

| Precision | Bytes per parameter | Why |
|---|---|---|
| FP16 / BF16 | 2 | 16 bits |
| FP8 | 1 | 8 bits |
| Q8 (GGUF Q8_0) | 1.0625 | 32 weights × 1 byte + a 2-byte scale = 34 bytes per 32 weights |
| Q4 (GGUF Q4_0) | 0.5625 | 32 weights × ½ byte + a 2-byte scale = 18 bytes per 32 weights |

The main model and each extra component (text encoders, VAE) are calculated separately, because text encoders are often run at a different precision. The VAE always stays at FP16 because it's small.

Example: FLUX.1-dev is 12B parameters, so at FP8 its weights take 12 × 1 = **12 GB**.

### 2. LLM KV cache

While generating, an LLM stores a Key and a Value vector for every token, in every layer, for every KV head:

```
KV cache = 2 × layers × KV heads × head dimension × context length × 2 bytes (FP16)
```

Example: Llama 3.1 8B (32 layers, 8 KV heads, head dimension 128) at 8,192 tokens:
2 × 32 × 8 × 128 × 8192 × 2 = 1,073,741,824 bytes ≈ **1.07 GB**.

Using *KV* heads matters: modern models use grouped-query attention, so they have far fewer KV heads than attention heads.

### 3. Image/video activations (approximate)

Diffusion models don't work on pixels. The VAE compresses the image (usually 8× per side, 16× for Wan 2.2 5B, HunyuanVideo 1.5 and Qwen-Image 2.1, 32× for LTX-2.3), then the transformer groups latent pixels into tokens (usually 2×2; 1×1 for HunyuanVideo 1.5, Qwen-Image 2.1 and LTX-2.3). With the usual numbers:

```
tokens per frame = (width / (8 × 2)) × (height / (8 × 2))
latent frames    = floor((frames − 1) / 4) + 1         (video VAEs compress time 4×)
tokens           = tokens per frame × latent frames
```

So a 1024×1024 image is 4,096 tokens, and an 832×480, 81-frame video is 52 × 30 × 21 = 32,760 tokens.

```
denoising activations = tokens × hidden size × 16 bytes        (ACTIVATION_BYTES_PER_TOKEN_DIM)
VAE decode peak       = pixels × 1500 bytes (× 4 frames for video)
activations           = the larger of the two (they happen one after the other)
```

**These two constants are rough rules of thumb**, loosely calibrated against what people report in practice. They're the least accurate part of the tool.

### 4. Overhead and peak

A fixed **0.8 GB** covers the CUDA context and the framework.

If "Unload text encoder" is ticked, the text encoders and the denoising stage never sit in VRAM together, so the peak is whichever stage is bigger. Otherwise everything is added up, which is the more cautious estimate.

### 5. Verdict

| Verdict | Rule |
|---|---|
| Fits | 10% or more of VRAM left free |
| Tight | fits, but less than 10% free |
| Won't fit | needs more than the card has |

When something won't fit, the tool checks whether overhead + activations + 25% of the main weights would fit. If so, it suggests CPU offloading (slow, but often workable).

### 6. Speed (relative, approximate)

- **LLMs** are limited by memory bandwidth, because every generated token reads all the weights once: `tokens/s ≈ bandwidth ÷ (weights + KV cache) × 50–80%`.
- **Image/video** models are limited by compute, so the tool compares theoretical FP16 tensor TFLOPS. When you pick FP8, it also shows the speed if your software does the maths in FP8 (for example ComfyUI's `--fast` option), using FP8 tensor TFLOPS. RTX 30-series and other Ampere cards have no FP8 tensor cores, so they stay at their FP16 speed and fall behind.

Speed is shown relative to an RTX 4070, as a range and a 1–5 rating, never as one precise number.

## Accuracy and limitations

These are **estimates, not guarantees**. Known gaps:

- Activation constants for image/video are rough (expect ±50% on that part).
- Real software varies: ComfyUI, diffusers, llama.cpp, vLLM and others all manage memory differently. Tiled VAE decoding, attention kernels and memory fragmentation all change the real number.
- Classifier-free guidance (running a positive and negative prompt as a batch of 2) can roughly double activations. This isn't modelled.
- Batch size is fixed at 1. LoRAs and ControlNets aren't included.
- The FP8 speed line assumes the full theoretical FP8 throughput; real FP8 gains in ComfyUI are usually smaller.
- Speed from TFLOPS or bandwidth alone ignores software efficiency, so cards can be mis-ranked by ±30% or more.
- Your desktop and other apps also use some VRAM on a consumer card.
- Rental prices change daily, and Vast.ai is a marketplace with constantly moving prices. The site refreshes them weekly ([`scripts/update-prices.js`](scripts/update-prices.js)); always check before renting.
- Data entries marked `"verified": false` haven't been checked against a primary source yet.

### Unverified values

Everything else was checked against an official source (NVIDIA whitepapers and datasheets, official model configs, Hugging Face parameter counts or weight-file headers). These values weren't, and the site shows a warning when you pick one:

| Entry | Unverified values | Why |
|---|---|---|
| HunyuanVideo (original) | 12.82B parameters, VAE 0.246B, text encoder 8.03B | Worked out from checkpoint file sizes; the paper only says "over 13B" |
| RTX 3060 12GB | 360 GB/s bandwidth, 25.5 TFLOPS | Not in any NVIDIA document we could read; calculated from SMs × clock |
| RTX 4060 Ti 16GB | 288 GB/s, 44.1 TFLOPS | Same |
| RTX 4060 8GB | 272 GB/s, 30.2 TFLOPS | Same |
| RTX 3060 Ti 8GB | 448 GB/s, 32.4 TFLOPS | Same |
| RTX 4070 Super 12GB | 504 GB/s, 71.0 TFLOPS | Same |
| RTX 4070 Ti Super 16GB | 672 GB/s, 88.2 TFLOPS | Same |
| RTX 5060 Ti 16GB | 448 GB/s, 47.4 TFLOPS | Same |

VRAM for every GPU is verified. If you can point to an official source for any of these, please [send a fix](CONTRIBUTING.md).

If your real-world numbers differ, please [report it](https://github.com/potionxyz/willitrun/issues/new?template=wrong-estimate.yml) with your settings and measured peak VRAM. That's how the constants get better.

## Adding a model or GPU

All data lives in [`data/models.json`](data/models.json) and [`data/gpus.json`](data/gpus.json). You don't need to touch any code. See [CONTRIBUTING.md](CONTRIBUTING.md) for the fields, what counts as a source, and how to test your change.

## Project structure

```
index.html            page layout
style.css             styles (light + dark)
src/estimate.js       all the maths (pure functions, no DOM)
src/app.js            UI: reads the form, calls estimate.js, draws results
data/models.json      model data
data/gpus.json        GPU specs and rental prices
scripts/generate-pages.js   builds the static model/GPU pages + sitemap
scripts/update-prices.js    fetches RunPod and Vast.ai prices into data/gpus.json
tests/                node --test suites
.github/workflows/    deploy (test → generate → publish), PR tests, weekly price update
```

## Licence

MIT. See [LICENSE](LICENSE).
