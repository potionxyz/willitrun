# Changelog

Each entry: what changed, and why (which signal or problem led to it).

## 2026-12-11
- **5 more models** (#7): FLUX.2 [klein] 9B, LTX-2.3 22B, Qwen3 8B, 14B and 32B, all checked against weight-file headers, configs and ComfyUI's official templates. *Why:* a competitor covers them, and they're among the most-downloaded current models.
- **Weekly automatic price updates** (#5). `scripts/update-prices.js` reads RunPod's pricing page and Vast.ai's live offers; a GitHub Action runs the tests and commits them every Monday. *Why:* rental prices change weekly and were going stale.

## 2026-12-10
- **"Best AI models for X GB" pages and FAQ structured data** (#11). One page per VRAM size (8 to 141 GB) listing every model at the best precision that fits, or the cheapest rental if none; FAQPage data on the homepage and every "Can I run" page. *Why:* a competitor ranks well with by-VRAM pages, and people search that way ("best image models for 12GB").
- **Usage events and feedback links** (#3). Anonymous counts of which model, precision and GPU people pick, plus "Report it" / "Ask for it" links on every result. *Why:* no way yet to tell what users want; the next features should be picked from real signals.
- **FP8 speed line, Wan 2.2 RAM note, price sources, keyboard-accessible table, calibration guide.** *Why:* outside review of the site.
- **14 more GPUs** (RTX 50 series, 8 GB cards, A40, RTX 6000 Ada, H200, RTX PRO 6000). *Why:* the list missed cards people own and rent.

## 2026-12-09
- **Redesign, 7 current models, cheapest-rental lead on model pages, sitemap dates, llms.txt.** *Why:* AI-visibility audit showed answers discuss newer models and rental cost.
- **Generated pages + SEO.** *Why:* people search exact "can I run X on Y" questions.
- **First release.**
