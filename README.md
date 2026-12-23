# B70 vLLM Cookbook

> **This book has moved.** It is now the [vLLM chapter](https://github.com/Treggat/B70-Inference-Cookbook/blob/main/vllm/README.md) of the [B70 Inference Cookbook](https://github.com/Treggat/B70-Inference-Cookbook), with its full history. This repository is archived: old links
> keep working, but nothing here is updated.

Recipes for serving LLMs on the **Intel Arc Pro B70 (32 GB)** with **vLLM 0.32 (XPU)**. Every recipe was run on
the same box, two B70s with one model per card, and every number in it is ours. Each recipe is one folder with its
page, patches, launcher, benchmarks and raw results.

## Recipes

| recipe | model | format | what's in it | speed on one B70 |
|---|---|---|---|---|
| [**Qwen3.8-27B 709-L**](qwen38-709l/README.md) | DavidAU's merged Qwen3.8-27B fine-tune | AWQ W4A16 | MTP speculative decoding that switches to drafts copied from the context when the output copies it (whole-file edits +50%), a shortlist draft head (-3.4% step time), probabilistic drafts (sampled prose +14-18%) and a V-split verify kernel (decode behind 210k of context +23%), vision and video, the full 262k context, three community patch sets stacked on one tree with per-patch measurements, and an attempt to train a DFlash2 drafter for the merge | 135 t/s one stream on code, 64 t/s on sampled prose, 239 t/s on whole-file edits, about 290 t/s across 4 |
| [**Nemotron 3.5 Lightning**](nemotron-3.5-lightning/README.md) | NVIDIA Nemotron 3.5 Lightning 30B-A3B (Mamba2 / attention / MoE hybrid) | W4A16 (int4 g64) | MTP speculative decoding from NVIDIA's own draft layer (extracted from one BF16 shard and made int4), an fp8 lm_head, finer prefix-cache hits, thinking budgets from `reasoning_effort` through a small plugin, a 400k window at 10 streams with a 2.7M-token KV pool and KV offload to a drive on vLLM main (a 217k context restored in 2.9 s), a same-day bake-off against gpt-oss-20b on speed, honesty and accuracy, and what we tried and dropped (n-gram and copy + MTP drafting, fp16 Mamba state) | 201 t/s one stream, 750 t/s across 10 on vLLM main; 221 and 1,114 across 16 on 0.32 (fp8 KV) |
| [**Qwen4-35B-A3B**](qwen4-35b-a3b-vision/README.md) | Alibaba Qwen4-35B-A3B (Gated DeltaNet / sparse attention / MoE hybrid with a 20B n-gram table), image and audio input on | AutoRound W4A16 (int4 g128), fp8 n-gram table | a config for one large conversation: 4 streams, a request of up to 700k tokens on a 734k pool (850k without audio), MTP with 4 draft tokens and a trimmed draft vocabulary, KV offload to an SSD on an Intel card (a 736k context back in 18 s, not 217 s) with the scheduler patch that makes it fast, eight hidden notes found at 736k, speed measured on real agent sessions, and audio input we trained ourselves: a frozen Qwen3-Omni encoder, a projector trained through the frozen int4 model on two B70s in two days, a vLLM plug-in, the public data recipe, and what the next round must change (weights not published) | 92-124 t/s one stream on real agent sessions; 346 t/s across 4 on benchmark prose |
| [**Qwen4-35B-A3B Heavy Deckard**](qwen4-35b-a3b-heavy-deckard/README.md) | DavidAU's abliterated Qwen4-35B-A3B fine-tune, image and audio input on | AutoRound W4A16 (int4 g128, grandfso's build), fp8 n-gram table | the Qwen4 recipe's engine, patches and flags with other weights, a request filter that makes DavidAU's Turbo Brilliance modes work in vLLM (his template is not shipped), and a bake-off against Qwen 4: refuses 0 of 100 benign prompts against 31, but 593 of 700 graded against 615, 12 loops of 200 against 2 and more invented answers; the heavy reasoning modes cost time without raising graded accuracy | 161 t/s one stream, 99 t/s each across 4 on short prompts |

Speeds are single-run measurements through an OpenAI-compatible endpoint. Each recipe page gives the conditions and
the noise.

## What the recipes share

- **The engine.** Most run vLLM 0.32.0 built from source for XPU in its own venv (the Qwen4 recipe needs vLLM main
  and says how to build it; Nemotron moved to that same build for KV offload), with torch 2.14.0+xpu, triton
  3.8.0+xpu and vllm-xpu-kernels 0.1.15.4 (the same pins as 0.31), since 2026-10-19.
  [`qwen38-709l/scripts/build_venv.sh`](qwen38-709l/scripts/build_venv.sh) builds it, and its git history holds the
  0.31 version. Each page marks which of its numbers were taken on 0.31; the gpt-oss page adds one extra check for
  its harmony library.
- **One card per model.** On a two-card box, pin each server to its card with `ZE_AFFINITY_MASK` (0 or 1). With
  torch 2.13 and later, the card is picked the Level Zero way, so don't also set `ONEAPI_DEVICE_SELECTOR`.
- **Check before you trust.** Every recipe ships a sanity test next to its speed bench. Run it after any change to
  flags, patches or weights.

## Adding a recipe

One folder per model, named after it, holding `README.md` (the page), `docs/`, and whichever of `patches/`,
`scripts/`, `serve/`, `bench/` and `results/` it needs. Paths in a recipe are relative to its own folder. Add one row
to the table above. When we stop running a recipe, its row moves to the Archive section and its folder stays. [AGENTS.md](AGENTS.md) has the full house rules (for people and AI agents alike), and
`python tools/check_docs.py` checks links, layout tables and hygiene before a commit.

## Archive

Recipes we no longer run. gpt-oss-20b and the 10-stream Qwen4 setup were served here and have since been replaced;
the other two were tested and not adopted. Their pages, patches and results stay in the repo as they were, because the fixes and the reasons are still
useful to someone with a B70. Nothing below is kept up to date.

| recipe | model | format | what's in it | speed on one B70 |
|---|---|---|---|---|
| [**gpt-oss-20b**](gpt-oss-20b/README.md) | OpenAI gpt-oss-20b, plus our anti-loop fine-tune ([weights](https://huggingface.co/Taggert2222/gpt-oss-20b-antidoom)) | MXFP4 | harmony tool calling with a strict tool-call grammar, a reasoning-effort cap, an [Antidoom](https://github.com/Liquid4All/antidoom) fine-tune trained on two B70s that removes doom loops, and what an agent harness does to make gpt-oss fake its tool calls | 117 t/s one stream, 826 t/s across 16 (fp8 KV) |
| [**Qwen4-35B-A3B, 10 streams**](qwen4-35b-a3b/README.md) (served, then replaced) | Alibaba Qwen4-35B-A3B (Gated DeltaNet / sparse attention / MoE hybrid with a 20B n-gram table) | AutoRound W4A16 (int4 g128), fp8 n-gram table | a 1M-token KV pool at 10 streams (16-bit recurrent state, embeddings in host RAM, fp8 output head, int4 draft layer), Qwen's 12-08 MTP head made int4, a row cache for the on-disk n-gram table, a profile of where a decode step goes, and at-depth numbers behind 79-95k prompts; runs on vLLM main, not 0.32 | 110 t/s one stream, 547 t/s across 10 on short prompts; 39-45 t/s per stream behind 79-95k with 10 streams |
| [**Inkling 2 Mini**](inkling-2-mini/README.md) (tested, not adopted) | Thinking Machines Inkling 2 Mini, 26B MoE with 3.4B active | official checkpoint (NVFP4 and MXFP8 experts) | the DSpark drafter and fp8 KV made to run on XPU, tile settings for the 4-bit expert kernel from a standalone sweep (+35% at 16 streams), and a bake-off against Nemotron 3.5 Lightning that it did not win: about a quarter of the speed and a fifth of the context, with one clear win on code inside a tool call | 51 t/s one stream, 252 t/s across 16 on code (fp8 KV) |
| [**Tiel-Coder 35B-A3B**](tiel-coder-35b-a3b/README.md) (tested, not adopted) | Tiel-Coder 35B-A3B, a Qwen3.6-35B-A3B class MoE with about 3B active | W4A16 (GPTQ int4 g128) | a patch that makes the TurboQuant 4-bit KV cache correct with a drafter in XPU graphs, an int4 MoE expert kernel for small decode steps, an int4 drafter, a standalone kernel bench, and the reason we withdrew it after an hour: 13-19 t/s per stream under real 40k-70k agent prompts, where short prompts had said 110 | 178 t/s one stream, 912 t/s across 16 on short prompts; 13-19 t/s per stream at 40k-70k in live use |

## Related

Before vLLM we ran Qwen3.8 on llama.cpp SYCL with our own kernel patches:
[b70-llamacpp-cookbook](https://github.com/Treggat/b70-llamacpp-cookbook).

## Credits

Each recipe credits the people and projects it builds on. Please go star them. The recipes were ported, tested,
measured and written with **Claude** (Anthropic), through Claude Code.

## License

Our code and docs: MIT ([LICENSE](LICENSE)). Upstream patches, kernels, models and training code keep their own
licenses, and each recipe says which.
