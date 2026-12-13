# Nemotron 3.5 Lightning: recipe

[← recipe page](../README.md)

What we run now on one B70, step by step: vLLM main (`0b77a0f7`), 10 streams, a 400k window and KV offload to a
drive, since 2026-12-13. The model steps (checkpoint, draft head, thinking budgets) are unchanged from the vLLM 0.32
config we ran from 2026-10-27; the engine, the stream count, the window and the offload are new. The 0.32 launcher is
one commit back, and its numbers are in [RESULTS](RESULTS.md#2026-10-27-and-before-vllm-0320-16-streams-a-131k-window).

## The model and the checkpoint

`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` (`NemotronHForCausalLM`) has 52 layers: 23 Mamba2 mixers, 6 attention
layers (32 query heads, 2 KV heads, head dim 128) and 23 MoE layers (128 experts, top-6, sigmoid router, one shared
expert, relu² activation). About 3B parameters are active per token. NVIDIA's model card gives a context of up to
1M tokens; the checkpoint's `config.json` says 262,144 (see [Serving](#serving)). NVIDIA also ships one
multi-token-prediction (MTP) layer for speculative decoding.

The BF16 weights (about 60 GB) don't fit on a 32 GB card, and NVIDIA's own FP8 (30.1 GB) leaves no room for KV.
NVFP4 runs on NVIDIA hardware only. We use
[useful-quants/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-W4A16](https://huggingface.co/useful-quants/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-W4A16):

- compressed-tensors GPTQ, **symmetric int4, group 64**, one 17.8 GB safetensors file (17,826,201,400 bytes)
- all routed and shared experts, the Mamba projections and attention q/k/v/o are int4; norms, Mamba A/D/dt/conv,
  the router, embeddings and `lm_head` stay BF16
- **the MTP layer is removed** (`num_nextn_predict_layers: 0`); we take it from NVIDIA's BF16 checkpoint below
- the chat template is NVIDIA's, unchanged

Symmetric int4 matters on XPU: vLLM's XPU int4 MoE path (`XPUExpertsWNA16`) accepts symmetric weights only. An AWQ
checkpoint with zero points gets no XPU MoE backend.

Download it and check it, from any folder with the Hugging Face CLI:

```sh
hf download useful-quants/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-W4A16 --local-dir /models/nemotron-3.5-lightning-w4a16
cd /models/nemotron-3.5-lightning-w4a16 && sha256sum -c SHA256SUMS
```

All 25 files must say OK.

## The MTP draft head

NVIDIA's BF16 repo keeps all 270 `mtp.*` tensors in its last shard (2,670,685,240 bytes), so you don't need the other
60 GB. We pin the revision we used. From any folder with the Hugging Face CLI:

```sh
hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 \
  config.json model.safetensors.index.json model-00014-of-00014.safetensors --local-dir /models/nemotron-bf16-mtp-src
cd /models/nemotron-bf16-mtp-src && echo "64577b275ca4e7e5266eae0903674f7f46ec2a8cbf4f4f1a3207f80d503cd1d0  model-00014-of-00014.safetensors" | sha256sum -c
```

Then, from this recipe's folder with the venv below, build a separate draft folder and make it int4:

```sh
/opt/b70/vllm-qwen4/venv/bin/python scripts/extract_mtp_head.py /models/nemotron-bf16-mtp-src /models/nemotron-3.5-lightning-w4a16 /models/nemotron-3.5-lightning-mtp-bf16
/opt/b70/vllm-qwen4/venv/bin/python scripts/quant_mtp_rtn.py /models/nemotron-3.5-lightning-mtp-bf16 /models/nemotron-3.5-lightning-mtp-w4a16
```

- `extract_mtp_head.py` writes `model.safetensors` with only the `mtp.*` tensors (2.49 GiB, BF16), NVIDIA's
  `config.json` (`num_nextn_predict_layers: 1`) and the tokenizer.
- `quant_mtp_rtn.py` makes the routed + shared experts and attention q/k/v/o symmetric int4 g64 (the target's format),
  keeps `eh_proj`, the router and the norms BF16: 0.68 GiB, round-trip error 0.10-0.11.
- The draft folder is passed to vLLM as `"model"` in `--speculative-config` (`method: "mtp"`), and vLLM loads it as
  `NemotronHMTPModel`. The W4A16 target and its quantization config stay untouched.

The int4 head beat the BF16 one on every count: faster (smaller draft reads), 19k more context per stream, and the
same acceptance ([RESULTS](RESULTS.md#step-by-step-speed-edits)).

## The engine

vLLM main at commit `0b77a0f7` (reports `0.1.dev1+g0b77a0f7d`), built from source for XPU exactly as in the Qwen4
recipe ([its RECIPE, "The engine"](../../qwen4-35b-a3b-vision/docs/RECIPE.md#the-engine)), plus one optional patch for the
fp8 lm_head. We serve Nemotron from the same venv as Qwen4. Run from this recipe's folder:

```sh
VLLM_ROOT=/opt/b70/vllm-qwen4/src/vllm /opt/b70/vllm-qwen4/venv/bin/python patches/lmhead-fp8/patch_nemotron_lmhead_fp8.py
```

- Everything Nemotron needs is in vLLM main: the NemotronH model and its MTP drafter (`vllm/models/nemotron_h/`), the
  Triton Mamba2 mixer, the XPU int4 MoE experts, the `nemotron_v3` reasoning parser, the `qwen3_coder` tool parser,
  and the tiered KV offload that works on this card.
- The patch hooks the NemotronH model file so that `B70_TARGET_LMHEAD_FP8=1` (the launcher's default) converts the
  BF16 head to per-row fp8 at load and frees it. If the venv already has the Qwen4 recipe's patch, its copy of
  riceharvest's helper and its `logits_processor.py` hook are reused; that is what we run. Otherwise the patch
  installs the helper (`patches/lmhead-fp8/b70_target_lmhead_fp8.py`, MIT, license beside it) and the hook itself;
  we did not run that branch on vLLM main. Without the patch the switch does nothing. The patch is idempotent and
  leaves a `.bak` of each file. It keeps the 0.32.0 layout's anchors too, but we did not re-run it on a 0.32 tree.
- **Why not 0.32:** Nemotron runs well on vLLM 0.32.0 without offload, and that is what we served until 2026-12-12.
  With the offload flags, 0.32 hangs on the first long prompt ([PITFALLS](PITFALLS.md#kv-offload-to-a-drive)).

## Serving

From this recipe's folder, with the venv above:

```sh
cp serve/nemotron.extra.example serve/nemotron.extra
VENV=/opt/b70/vllm-qwen4 MODEL=/models/nemotron-3.5-lightning-w4a16 CARD=0 sh serve/serve-nemotron.sh 8000
```

The launcher holds the base flags; `nemotron.extra` is appended last and turns on the rest of what we run. To serve
without offload, delete the three `--kv-...` flags from `nemotron.extra`.

| flag / setting | why |
|---|---|
| `--max-model-len 400000 --max-num-seqs 10` | 10 streams with a 400k limit; the pool is 2,728,813 tokens, so 6.8 streams fit at the full 400k and 10 fit at 272k each |
| `--kv-cache-dtype fp8` | only 6 of 52 layers keep KV: about 3 KB per token in fp8 |
| `--tool-call-parser qwen3_coder --enable-auto-tool-choice` | Nemotron writes tool calls in the Qwen3-Coder XML form |
| `--reasoning-parser nemotron_v3` | splits thinking into `reasoning_content`; also needed for thinking budgets |
| `FULL_DECODE_ONLY` graphs (.extra) | decode at 1 stream 24.6 → 121.3 t/s (measured on 0.32) |
| `--enable-prefix-caching --prefix-match-unit 64` (.extra) | cache hits inside a block: 16 long chats sent again 10.1 → 2.0 s (4.1 s with MTP on) |
| `--speculative-config {"method":"mtp","model":<int4 draft folder>,"num_speculative_tokens":3}` (.extra) | decode +57% at 1 stream, +39% at 16 |
| `--gpu-memory-utilization 0.93` (.extra) | a larger pool; on 0.32 at 16 streams it held 16 × 69k at once with 0 preemptions |
| `--kv-offloading-size 6` + `--kv-transfer-config ...` (.extra) | KV offload to a drive, next section |
| `B70_TARGET_LMHEAD_FP8=1` (launcher) | +11% at 1 stream, +5% at 16 (needs the patch) |
| `VLLM_TUNED_CONFIG_FOLDER=../ssm-configs` (launcher) | Mamba state update 163 → 86 µs per call at 16 streams |
| `../plugin` on `PYTHONPATH` (launcher) | `reasoning_effort` → thinking budget (below) |

About `--prefix-match-unit 64`: with prefix caching on, vLLM uses `mamba_cache_mode=align` and raises the attention
block to the Mamba state page (4,224-4,416 tokens here). Without a finer match unit a cache hit can only end on a block
edge, so each re-sent chat computes its last partial block again. With 64 it can end inside a block. Cached and cold
answers matched within greedy noise ([RESULTS](RESULTS.md#prefix-cache-granularity-speedpmu64-filljson-speedmamba-block-1056json-cache-checkout)).

The rows that quote a speed-up were measured on vLLM 0.32 at 16 streams and not re-measured on main.

**About the 400k window.** The checkpoint's `config.json` has `max_position_embeddings: 262144`, so vLLM prints a
warning for a larger `--max-model-len` and still loads. NVIDIA's card gives 1M as the model's limit. A 326,332-token
prompt recalled 8 of 8 planted facts here; we did not test between 330k and 400k. The window is a limit per stream,
not a reservation: all running streams share the pool. If a router or agent harness sits in front, it has its own
context setting per model; raise that too, or the agents keep compacting at the old size
([RESULTS](RESULTS.md#why-the-window-grew-compactions-131k-windowtsv) has what compaction cost us at 131k).

Check the log on the first load for these lines:

- `XPUExpertsWNA16 [w=int4, a=none]`: the experts are int4.
- `Model loading took 16.97 GiB`
- `XPU KV cache size: 2,728,813 tokens`
- `Using SSM config from ...` pointing at `ssm-configs/` (below). We set the same folder on vLLM main and the file
  name matches what main looks for with fp32 state, but we did not capture this line there.
- `Created TieringOffloadingManager with primary tier (lru, 419 chunks) and 1 secondary tier(s)` (offload is on).
- `Using SSM config from ...` pointing at `ssm-configs/`. "Using default Mamba SSU config" means the tuned file was
  not found (see [PITFALLS](PITFALLS.md#mamba-state-update-config)).
- `[B70] target lm_head fp8: 131072x2688, fp16 freed` (the fp8 head is on).
- `nemoeffort: budgets {...}, default 8192` (the plugin is loaded).

A load takes about 4 to 6 minutes, most of it warming up the Mamba2 Triton kernels.

## KV offload to a drive

vLLM's native offload in tiered mode: a 6 GiB RAM tier in `/dev/shm`, then plain files in a folder. A context that
left the card (a restart, another model loaded on the card, a full pool) comes back from the drive instead of being
read again: 2.9 s against 71-76 s for a 217k prompt ([RESULTS](RESULTS.md#deep-prompts-and-restore-from-the-drive-needleout)).

1. Make a folder on a drive you can wear out and point `root_dir` in `nemotron.extra` (and `KV_DIR`) at it. The
   example uses `/kvcache`.
2. Give the container at least 8 GiB of `/dev/shm`. The RAM tier (6.44 GB here) must be larger than the largest
   context you want restored; a 400k context is about 1.9 GB at 4.6 KB per token.
3. When the folder exists and the `.extra` has `--kv-offloading-size`, the launcher starts the Qwen4 vision recipe's
   [`kv-janitor.sh`](../../qwen4-35b-a3b-vision/scripts/kv-janitor.sh) (deletes the oldest files above `KV_CAP_GIB`,
   default 40) and [`kv-shm-clean.sh`](../../qwen4-35b-a3b-vision/scripts/kv-shm-clean.sh) (frees the RAM tier when
   the engine exits).

What it costs: contexts are written as they are read, about 1 GB a minute under our agent load (37.4 GB in a
35-minute run that read back 0.7 GB), about 7 GB of host RAM, and cold reads about 7% slower. We keep it on for the
restarts and model swaps. The restore-speed patch the Qwen4 vision recipe carries is not applied here; a 217k
restore took 2.9 s without it.

## Thinking: on, off and budgets

Thinking is on by default. Nemotron's template only knows `enable_thinking`; vLLM turns `reasoning_effort: none`
into `enable_thinking: false` by itself. Every other effort level was ignored, so thinking was unbounded (up to about
22k tokens on hard items). The plugin in `../plugin/` (`nemoeffort`) sets `thinking_token_budget` from the effort level
when a request did not set one itself:

| request sends | thinking |
|---|---|
| `"reasoning_effort": "none"` (or `"chat_template_kwargs": {"enable_thinking": false}`) | off |
| `"reasoning_effort": "minimal"` / `"low"` / `"medium"` / `"high"` | 512 / 2,048 / 4,096 / 8,192 tokens |
| `"reasoning_effort": "xhigh"` or `"max"` | unbounded |
| no `reasoning_effort` | `NEMO_DEFAULT_BUDGET` (launcher default 8,192) |
| its own `"thinking_token_budget": N` | N (always wins) |

On 700 graded items every budget beat no budget (540-543 → 557-567 correct), mostly because far fewer answers ran out
of room mid-thought ([RESULTS](RESULTS.md#thinking-budgets-gateseffort-plugin-graded-pairedcsv)). Set
`NEMO_EFFORT_BUDGETS` / `NEMO_DEFAULT_BUDGET` to change them, or `PLUGIN_DIR=` (empty) to turn the plugin off. The
budget bounds thinking, not total length: on a very hard question the model keeps working in the visible answer, so
still send a sensible `max_tokens`.

Check the plugin offline (no GPU) from this recipe's folder with the venv; it must end "20/20 passed":

```sh
PYTHONPATH=$PWD/plugin /opt/b70/vllm-qwen4/venv/bin/python plugin/selftest.py
```

A plain request, from any shell:

```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "nemotron", "messages": [{"role": "user", "content": "What is 17*23?"}], "reasoning_effort": "none"}'
```

NVIDIA's recommended sampling is temperature 1.0, top_p 0.95. If a router in front of vLLM sends the same request to
gpt-oss as well, don't add `thinking_token_budget` there: our gpt-oss server answers HTTP 400 for it. Send
`reasoning_effort` and let the plugin map it.

## Checks after a change

From this recipe's folder, with the server above on port 8000:

```sh
python ../gpt-oss-20b/bench/tool_flow.py http://localhost:8000 nemotron --sessions 6 --turns 8
python bench/cachecheck.py http://localhost:8000 nemotron
BASE_URL=http://localhost:8000/v1 MODEL=nemotron python bench/crossing_nemo.py 12000 6
BASE=http://localhost:8000 MODEL=nemotron python ../qwen4-35b-a3b-vision/bench/needle.py needles 200000
```

- tool_flow: 0 format faults expected (we saw 0-1 in about 170 calls per run).
- cachecheck: cached vs cold answers identical apart from greedy noise; run it twice if one question differs.
- crossing: Nemotron slips at `func_95` with or without any change, so compare against a run without the change.
- needle: 8 of 8 facts. Run it, restart the server and run it again: the second run should start in a few seconds
  with almost all prompt tokens cached. That is the offload restore.
- On vLLM main we ran tool_flow, cachecheck and needle (2026-12-13); crossing was last run on 0.32.
- For edits and speed we used the 709-L recipe's `editbench.py` and `bench.py` with `MODEL=nemotron`.

## Tuning the Mamba state update for your card

We ship our tuned config in [`../ssm-configs/`](../ssm-configs/). It is keyed by the device name your driver reports.
If yours differs, run vLLM's own benchmark from the venv's source tree with the card pinned:

```sh
cd /opt/b70/vllm-qwen4/src
unset ONEAPI_DEVICE_SELECTOR; export ZE_AFFINITY_MASK=0 PYTHONPATH=$PWD
../venv/bin/python benchmarks/kernels/benchmark_selective_state_update.py --headdim 64 --dstate 128 --ngroups 8 \
  --nheads 64 --batch-sizes 1 2 4 8 12 16 20 24 32 --save-configs --compare --validate
```

Our run is in [`../results/ssm-tuning.txt`](../results/ssm-tuning.txt): 9 of 9 sizes validated, 1.2× to 5.1× faster
than the default heuristic.
