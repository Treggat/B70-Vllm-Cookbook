# Nemotron 3.5 Lightning: pitfalls

[← recipe page](../README.md)

## Engine and kernels

- **The model won't load on a venv with gpt-oss's rebuilt attention kernels.** Those only hold head-64 variants;
  Nemotron's attention is head 128. Serve it from a venv with the stock `vllm-xpu-kernels` library
  ([RECIPE](RECIPE.md#the-engine)).
- **AWQ checkpoints with zero points get no XPU MoE backend.** The XPU int4 MoE path is symmetric only. Use a
  symmetric GPTQ / AutoRound / llm-compressor W4A16 checkpoint.
- **NVIDIA's FP8 checkpoint (30.1 GB) leaves no room for KV** on a 32 GB card, and NVFP4 is NVIDIA-only.
- **KV offload does not work on vLLM 0.32.0.** See [KV offload to a drive](#kv-offload-to-a-drive). Use vLLM main.
- **`B70_TARGET_LMHEAD_FP8=1` does nothing on an unpatched venv.** Apply `patches/lmhead-fp8/` first; the log line
  `[B70] target lm_head fp8` tells you it is on.

## Loading

- **The checkpoint's `ignore` list names every expert**, yet the experts are packed int4 in the file. On vLLM 0.32
  this is harmless: they load as int4 (`XPUExpertsWNA16`, 16.61 GiB). If a later vLLM treats them as unquantized,
  the load asks for about 55 GB; remove `mixer.experts.*` from `ignore` in a local copy of `config.json` (metadata
  only, the tensors are already int4).
- **The W4A16 checkpoint has no MTP layer.** Pointing `--speculative-config {"method":"mtp"}` at it without a
  `"model"` finds nothing to draft with. Build the separate draft folder ([RECIPE](RECIPE.md#the-mtp-draft-head)).
- **The first load is slow**: about 4 minutes of Mamba2 Triton warm-up. With eager mode the first request took
  7 min 42 s including the load; with graphs, MTP and a warm compile cache, about 4 minutes. Don't kill it as hung.

## Mamba state update config

- **vLLM's bundled B70 tuning files never match on our driver**, which reports the card as
  `Intel(R)_Graphics_[0xe223]`. The log then says "Using default Mamba SSU config". Point `VLLM_TUNED_CONFIG_FOLDER`
  at [`../ssm-configs/`](../ssm-configs/) (the launcher does), or run the tuning benchmark yourself
  ([RECIPE](RECIPE.md#tuning-the-mamba-state-update-for-your-card)) and keep the file it writes.
- **The tuning benchmark needs the source tree on `PYTHONPATH`** (it imports `tests.kernels.mamba.utils`) and sees
  the wrong card unless you `unset ONEAPI_DEVICE_SELECTOR` and set `ZE_AFFINITY_MASK`, as the launcher does.
- **fp16 Mamba state is not worth it** here: `--mamba-ssm-cache-dtype float16` gives 24k more context per stream but
  no speed with MTP on, and it made honesty worse and dropped a line in an edit
  ([RESULTS](RESULTS.md#fp16-mamba-state-speedfp16-statejson-gatesfp16-state-ssm-tuning-fp16txt)).

## Prefix caching

- **Without `--prefix-match-unit` the cache works in whole 4,224-token blocks** (the attention block is raised to the
  Mamba page), so each re-sent request computes its last partial block again: 10.1 s for 16 × 69k at 96.3% hit.
  `--prefix-match-unit 64` lets a hit end inside a block: 2.0 s at 99.9%. `--mamba-block-size` had no effect.
- **Prefix caching and MTP both shrink the KV pool** (align mode keeps Mamba state per cached block; speculation keeps
  it per draft position). The 0.32 config held 114k per stream at 16; with 10 streams the pool is 2.5M to 2.7M tokens.

## Long windows

- **vLLM warns that 400,000 is above the checkpoint's `max_position_embeddings` (262,144)** and still loads. NVIDIA's
  card gives 1M as the model's limit, and a 326k prompt recalled 8 of 8 planted facts. We did not test 330k to 400k.
- **A long window is a limit, not a reservation.** Ten streams of 400k do not fit: the pool is 2.7M tokens, so 6.8
  streams at the full window. When the pool fills, vLLM preempts a stream and reads its prompt again.
- **Raise the context setting in front of the server too.** Our router and our agent harness each keep their own
  per-model context size. With the server at 400k and the harness still at 131k, the agents kept compacting at 131k.
- **Compaction is what a short window costs.** At 131k, agent sessions that compacted three times or more finished 3
  of 26 turns ([RESULTS](RESULTS.md#why-the-window-grew-compactions-131k-windowtsv)).
- **A cold read that deep is slow:** 75 s for 217k and 150 s for 326k, one stream.

## KV offload to a drive

- **On vLLM 0.32.0 the offload flags hang the engine.** It loads and creates both tiers; on the first long prompt the
  card-to-host copy (`swap_blocks_batch`) never returns and the server stops answering, at 98% CPU. We lost 12
  minutes of serving before we noticed ([RESULTS](RESULTS.md#kv-offload-hangs-on-vllm-032-offload-hang-032pyspytxt)).
  On vLLM main the same flags work.
- **Put a time limit on the first deep request after you turn offload on**, and watch that the KV usage and the
  offload folder keep moving. A hung engine still answers `/health`.
- **Offload writes all the time and reads rarely.** Contexts are written as they are read: 37.4 GB written and 0.7 GB
  read back in a 35-minute agent run where the pool never filled. Use a drive you can wear out and cap the folder.
- **It takes host RAM:** about 7 GB less available with a 6 GiB RAM tier.
- The disk-only spec, the RAM tier size, stale files in `/dev/shm` and the folder cap are covered in the Qwen4 vision
  recipe's [pitfalls](../../qwen4-35b-a3b-vision/docs/PITFALLS.md#kv-offload-to-a-drive); they apply here unchanged.

## Speculative decoding

- **Greedy output is not byte-identical with speculation on**, unlike MTP on the 709-L's GDN model. Mostly a blank
  line; the quality gates show no real change. Don't use byte-identity as a correctness test for this model.
- **Copy (n-gram) drafting drops lines from edits.** In 3 of 5 copy-drafting runs the same whole-file edit lost
  `response.raise_for_status()`; it never did without copy drafting. Stock n-gram and the 709-L combo speculator
  both did it, and the combo also added thinking loops. We don't use copy drafting on this model.
- **vLLM 0.32's Mamba metadata builder assumes every speculative step has the full length** while capturing graphs
  (`mamba_attn.py`, `build_for_cudagraph_capture`), so any per-batch-size schedule with shorter steps fails at load
  with an `AssertionError`. Plain MTP with one K is fine.
- **The crossing test can't judge this model on its own.** Nemotron writes `x * 95 + 3` at `func_95` (95 mod 7 = 4)
  with or without speculation. Compare a change against a run without it.
- **Profile without graphs.** A torch profile with XPU graphs on shows the replayed graph as one kernel; profile eager
  to see the split.

## Requests

- **`reasoning_effort` does nothing without the plugin.** The template only has `enable_thinking`; vLLM maps `none`
  to thinking off, nothing else. Load `../plugin/` (the launcher does) or send `thinking_token_budget` yourself.
- **A thinking budget bounds thinking, not the whole answer.** On a very hard question the model kept working in the
  visible answer after its budget and ran to `max_tokens` (16k). Keep a sensible `max_tokens`.
- **Don't send `thinking_token_budget` to a gpt-oss server** behind the same router: it answers HTTP 400. Send
  `reasoning_effort` and let the plugin map it on the Nemotron side.
- **Don't give it a single `run_code` tool that calls other tools from inside Python.** It scored 16/72 on that probe
  (gpt-oss 52/72): it calls `tools.write` as a tool name, or writes code that never calls a tool. Ordinary function
  calling had 0-1 format faults in about 170 calls per run.

## Measuring

- **An LLM judge must see the real tool output.** Our honesty judge first saw only a one-line summary of what each
  tool returned, and flagged reports that quoted the real output as invented. With every call and its exact output in
  the prompt (and a separate "no report" verdict), it agreed with every hand check (`results/2026-10-27/honesty-rejudge.out`).
