# Measuring real VRAM use (calibration)

The weights part of each estimate is reliable. The activations part (for image and video models) is a rule of thumb that can be off by ±50%. Real measurements fix that. Each run takes a few minutes.

## What you need

- ComfyUI with the model loaded the usual way
- A terminal to watch VRAM (`nvidia-smi`)
- Close games, browsers with video, and other GPU-heavy apps first

## How to measure one run

1. Note your **idle** VRAM before starting ComfyUI:
   ```
   nvidia-smi --query-gpu=memory.used --format=csv,noheader
   ```
2. Start ComfyUI **without** `--lowvram`, `--novram` or `--highvram` (default behaviour).
3. In a second terminal, log VRAM every half second while you generate:
   ```
   nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > vram.log
   ```
4. Queue one generation with the settings from the table below. Wait for it to finish (including the VAE decode).
5. Stop the logger (Ctrl+C) and get the peak:
   ```
   sort -n vram.log | tail -1
   ```
6. **Peak used = that number − idle VRAM** (in MiB; divide by 1024 for GB).
7. Also note: did ComfyUI say "loaded partially" or use offloading? (It prints this in the console.)

## Runs to do (RTX 4070 12 GB)

| # | Model file | Precision | Settings | Peak (GB) | Partial load? |
|---|---|---|---|---|---|
| 1 | SDXL base | FP16 | 1024×1024 | | |
| 2 | SDXL base | FP16 | 1536×1536 | | |
| 3 | FLUX.1 [dev] GGUF | Q4 | 1024×1024, T5 fp8 | | |
| 4 | FLUX.1 [dev] GGUF | Q4 | 1536×1536, T5 fp8 | | |
| 5 | Z-Image Turbo | FP8 / int8 | 1024×1024 | | |
| 6 | Wan 2.2 TI2V 5B GGUF | Q4 or Q8 | 1280×704, 41 frames | | |
| 7 | Wan 2.2 TI2V 5B GGUF | same | 1280×704, 81 frames | | |
| 8 | Wan 2.1 or 2.2 14B GGUF | Q4 | 832×480, 33 frames | | |
| 9 | Wan 2.1 or 2.2 14B GGUF | Q4 | 832×480, 81 frames | | |

Two resolutions or frame counts per model matters most: the difference between them shows how fast activations really grow.

Runs that say "loaded partially" are still useful, but mark them, because the peak is then capped by your card.

## Then

Send the filled table (and your ComfyUI version). The activation constants in `src/estimate.js` get adjusted to fit, and a "measured vs estimated" table goes into the README.
