# Qwen4-35B-A3B: recipe

[← recipe page](../README.md)

What we run now on one B70, step by step. Paths are relative to the recipe folder (`qwen4-35b-a3b/`); the patch, the draft-head script and the benches moved to the [active recipe](../../qwen4-35b-a3b-vision/README.md#layout) and are linked from here. The config
is from 2026-12-11.

## The model and the checkpoint

`Qwen/Qwen4-35B-A3B` has 40 layers in ten groups of four: three Gated DeltaNet layers (a fixed-size recurrent
state) and one Qwen Sparse Attention layer, each followed by a MoE block (256 experts, 8 routed plus 1 shared).
Layer 2 reads a 20.48B-parameter n-gram embedding table (PLE), 16 rows per token. One MTP layer drafts tokens for
speculative decoding. Native context is 1,048,576 tokens.

Qwen's own FP8 checkpoint puts 39.7 GB on the card, which does not fit. We use
[chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-FP8PLE](https://huggingface.co/chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-FP8PLE):

- routed experts: AutoRound symmetric int4, group 128, `auto_round:auto_gptq` packing
- attention, routers, hyper-connections, embeddings, output head, the MTP layer and the vision tower: BF16
- the n-gram table: fp8 e4m3, 19.07 GiB, in its own files; it stays on disk

Symmetric int4 matters on XPU: the int4 MoE path accepts symmetric weights only.

## The engine

vLLM main, built from source for XPU in its own venv. We used commit `0b77a0f7` (2026-12-11), which reports
`0.1.dev1+g0b77a0f7d`. Main has the Qwen4 XPU backend (`vllm/models/qwen4_exp/xpu/`): the sparse attention in
Triton, the nvfp4 KV cache, the MTP drafter and the on-disk n-gram table. vLLM 0.32, which the other recipes use,
does not know this model.

Pins come from the checkout's `requirements/xpu.txt`: torch 2.15.0+xpu, triton 3.9.0+xpu, vllm_xpu_kernels 0.1.18,
auto_round_lib 0.17.0. Build it from the checkout, with the venv's python:

```sh
python3 -m venv /opt/b70/vllm-qwen4/venv
git clone https://github.com/vllm-project/vllm /opt/b70/vllm-qwen4/src && cd /opt/b70/vllm-qwen4/src
git checkout 0b77a0f7
export PIP_EXTRA_INDEX_URL="https://download.pytorch.org/whl/xpu https://wheels.vllm.ai/xpu/"
VLLM_TARGET_DEVICE=xpu ../venv/bin/python -m pip install -r requirements/xpu.txt
VLLM_TARGET_DEVICE=xpu ../venv/bin/python -m pip install --no-build-isolation -e .
```

The precompiled Rust front end did not build here, so the server runs the Python front end. A shallow clone has no
tags, which is why the version reads `0.1.dev1`.

## The patch

From this recipe's folder:

```sh
VLLM_SRC=/opt/b70/vllm-qwen4/src/vllm /opt/b70/vllm-qwen4/venv/bin/python ../qwen4-35b-a3b-vision/patches/patch_qwen4_b70.py
```

It edits the checkout in place, keeps a `.bak-b70` of each file, and stops if an anchor does not match. Each change
does nothing unless its variable is set; the launcher sets the first three.

| variable | what it does | measured here |
|---|---|---|
| `B70_EMBED_UVA=1` | wraps the input embedding table with vLLM's host-RAM offloader; needs `--cpu-offload-gb 2 --cpu-offload-params embed_tokens` | with the next one: pool 727,180 → 914,810 |
| `B70_TARGET_LMHEAD_FP8=1` | converts the output head to fp8 with a per-row scale at load and frees the BF16 copy; the MTP layer shares this head, so one hook covers both | see above |
| `B70_PLE_CACHE_SLOTS=N` | a direct-mapped host cache of N n-gram rows in front of the disk reads; 4,194,304 slots hold 512 MiB | 450.4 → 490.8 t/s at 10 streams |
| `B70_PLE_MMAP=1` | reads n-gram rows through memory maps; slower on our network-style share, off | dropped |

vLLM also has a stock fp8 head (`--quantization-config` with `fp8_per_channel_static` on `lm_head`), which
[Vcvzgbzz measured](https://github.com/Vcvzgbzz/qwen4-35b-3Ab-b70-cookbook) as identical to a hand-written one. We
have not switched to it yet.

## The draft layer

The checkpoint ships an older MTP layer. Qwen updated it on 2026-12-08, and the new one is accepted far more often
at the second and third draft position ([RESULTS](RESULTS.md#draft-depth-and-the-12-08-head)). The official repo
keeps its 31 `mtp.*` tensors in the last three shards:

```sh
hf download Qwen/Qwen4-35B-A3B --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  model.safetensors.index.json model-00031-of-00033.safetensors model-00032-of-00033.safetensors \
  model-00033-of-00033.safetensors --local-dir /models/qwen4-official-mtp
/opt/b70/vllm-qwen4/venv/bin/python ../qwen4-35b-a3b-vision/scripts/quant_qwen4_mtp.py /models/qwen4-official-mtp \
  /models/qwen4-35b-a3b-mtp1208-w4a16-g128 /models/Qwen4-35B-A3B-W4A16-G128-FP8PLE
```

- [`quant_qwen4_mtp.py`](../../qwen4-35b-a3b-vision/scripts/quant_qwen4_mtp.py) rounds the MTP layer's 768 expert projections to symmetric int4, group 128, and writes them
  in the checkpoint's own packing (`qweight`, `qzeros`, `scales`). Everything else in the layer stays BF16. The
  folder is 0.49 GiB against 1.6 GiB of BF16.
- It reads both layouts: Qwen's stacked tensors (`experts.gate_up_proj`, gate rows first) and the per-expert tensors
  the checkpoint uses. The third argument is where `config.json` and the tokenizer files come from.
- The folder's `quantization_config` names a block that matches nothing and lists only `mlp.experts` in
  `extra_config`, so vLLM treats the routed experts as int4 and nothing else.
- Pass the folder as `"model"` in `--speculative-config`. Stock vLLM main loads a draft folder with its own
  quantization config; the input embeddings and output head come from the target.

## Serving

From this recipe's folder:

```sh
cp serve/qwen4.extra.example serve/qwen4.extra
VENV=/opt/b70/vllm-qwen4 MODEL=/models/Qwen4-35B-A3B-W4A16-G128-FP8PLE CARD=0 sh serve/serve-qwen4.sh 8000
```

The launcher's base line is a safe eager config; `qwen4.extra` is appended last and turns on what we run:

| flag / setting | why |
|---|---|
| `--max-model-len 131072 --max-num-seqs 10` | 10 agent sessions; the pool holds 100k per stream at 10 |
| `--language-model-only` | text only; the vision tower is not loaded |
| `--engram-config.cpu_offload true --engram-config.disk_offload true` | the 19 GiB n-gram table stays in its files and is read row by row; host RAM stays flat |
| `--no-enforce-eager` + `FULL_DECODE_ONLY` graphs (.extra) | the eager base line is for a first load only; every speed on this page is with graphs |
| `cudagraph_capture_sizes` (.extra) | must contain streams × (1 + draft tokens) for every stream count: with MTP-2, multiples of 3 up to 30 ([PITFALLS](PITFALLS.md#graph-sizes-and-draft-depth)) |
| `--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8` (.extra) | the model is trained for a 4-bit KV cache; only 10 of 40 layers keep one |
| `--enable-prefix-caching --prefix-match-unit 64` (.extra) | a re-sent 95k chat starts in under a second |
| `--speculative-config {"method":"mtp","model":<int4 draft folder>,"num_speculative_tokens":2}` (.extra) | fastest at 10 streams with the 12-08 head |
| `--mamba-ssm-cache-dtype bfloat16` (.extra) | the model config asks for a float32 recurrent state; 16-bit is 17% more pool |
| `--cpu-offload-gb 2 --cpu-offload-params embed_tokens` (.extra) | the input embeddings in host RAM (needs the patch) |
| `--gpu-memory-utilization 0.96` (.extra) | 999,762-token pool; 0.97 gives 1,040,440 and is where our one soak crash happened |
| `--max-num-batched-tokens 8192` (.extra) | costs about 0.35 GiB of working memory over 4096 |
| `VLLM_XPU_INC_WNA16_BACKEND=w4a16` (launcher) | the default int4 backend needs AVX-512 on the host CPU ([PITFALLS](PITFALLS.md#the-int4-backend-needs-avx-512)) |

Check the log on the first load for these lines:

- `Resolved architecture: Qwen4MoeForConditionalGeneration`
- `moe | 40 | XPUExpertsWNA16 [w=int4, a=none]` for the target, and one more for the draft folder
- `Total CPU offloaded parameters: 0.95` and `[B70] target lm_head fp8: 248320x2048, fp16 freed`
- `Model loading took 20.21 GiB` and `XPU KV cache size: 999,762 tokens`

## Effort names

The checkpoint's encoder accepts `reasoning_effort` `off`, `low`, `high` and `xhigh` only (vLLM maps `none` to
off). `medium`, `minimal` and `max` get HTTP 400, and so does `enable_thinking: false` together with any effort.
Agent clients send those. We apply
[Vcvzgbzz's `encoder_effort_aliases.py`](https://github.com/Vcvzgbzz/qwen4-35b-3Ab-b70-cookbook/blob/3aae605882ca140616bfc7ff2a14d8c15ef7e8ad/patches/encoder_effort_aliases.py)
to `encoding_qwen4.py` in the model folder and in the draft folder. It maps `medium` to `high`, `minimal` to `low`,
`max` to `xhigh`, and lets an explicit `enable_thinking` win. Re-apply it after re-downloading the checkpoint.

Qwen's recommended sampling is temperature 1.0, top_p 0.95, top_k 20 with thinking, and 0.7 / 0.8 / 20 with
presence penalty 1.5 without.

## Checks after a change

From this recipe's folder, with the server above on port 8000:

```sh
python ../qwen4-35b-a3b-vision/bench/kvsanity.py --model qwen4 --base http://localhost:8000
THINK=1 N=24 python ../qwen4-35b-a3b-vision/bench/kvsanity.py --model qwen4 --base http://localhost:8000
python ../gpt-oss-20b/bench/tool_flow.py http://localhost:8000 qwen4 --sessions 10 --turns 8
python ../qwen4-35b-a3b-vision/bench/speed.py 1,4,10
CORPUS=/opt/b70/vllm-qwen4/src/vllm python ../qwen4-35b-a3b-vision/bench/depth.py 340000 10
```

- kvsanity: 40/40 with thinking off and 24/24 with thinking on. A 4-bit cache with a drafter inside graphs is the
  combination that wrote garbage on another model here, so run this after every cache or drafter change.
- tool_flow: 0 format faults expected (we saw 0 in 52, 51 and 43 calls).
- depth: quote speeds from this test, not from `speed.py`, when the traffic is long agent turns.
