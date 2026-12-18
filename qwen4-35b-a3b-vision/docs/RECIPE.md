# Recipe: the Qwen4-35B-A3B main-agent seat, step by step

[← recipe page](../README.md)

How to build and serve this seat on one B70, from an empty box. Paths are relative to the recipe folder
(`qwen4-35b-a3b-vision/`). The config is from 2026-12-12. The sections below build the engine, the checkpoint, the
base patch and the draft head; "Set it up" adds the two patches and the flags that make this seat. The
[10-stream recipe](../../qwen4-35b-a3b/README.md), an older setup of the same model that we no longer run, is
archived and not needed to build this one.

## The model and the checkpoint

`Qwen/Qwen4-35B-A3B` is a multimodal model. Its language model has 40 layers in ten groups of four: three Gated DeltaNet layers (a fixed-size recurrent
state) and one Qwen Sparse Attention layer, each followed by a MoE block (256 experts, 8 routed plus 1 shared).
Layer 2 reads a 20.48B-parameter n-gram embedding table (PLE), 16 rows per token. One MTP layer drafts tokens for
speculative decoding. Native context is 1,048,576 tokens.

Qwen's own FP8 checkpoint puts 39.7 GB on the card, which does not fit. We use
[chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-FP8PLE](https://huggingface.co/chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-FP8PLE):

- routed experts: AutoRound symmetric int4, group 128, `auto_round:auto_gptq` packing
- attention, routers, hyper-connections, embeddings, output head, the MTP layer and the vision tower: BF16
- the n-gram table: fp8 e4m3, 19.07 GiB, in its own files; it stays on disk

Symmetric int4 matters on XPU: the int4 MoE path accepts symmetric weights only.

Download it (43 GB, of which 19 GiB is the fp8 n-gram table that stays on disk):

```sh
hf download chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-FP8PLE --local-dir /models/Qwen4-35B-A3B-W4A16-G128-FP8PLE
```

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

Run this from this recipe's folder (`qwen4-35b-a3b-vision/`):

```sh
VLLM_SRC=/opt/b70/vllm-qwen4/src/vllm /opt/b70/vllm-qwen4/venv/bin/python patches/patch_qwen4_b70.py
```

It edits the checkout in place, keeps a `.bak-b70` of each file, and stops if an anchor does not match. Each change
does nothing unless its variable is set; the launcher sets the first three. The two patches under "Set it up" come after this one.

| variable | what it does | measured on the archived 10-stream config |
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
at the second and third draft position ([archived 10-stream RESULTS](../../qwen4-35b-a3b/docs/RESULTS.md#draft-depth-and-the-12-08-head)). The official repo
keeps its 31 `mtp.*` tensors in the last three shards:

Run these from this recipe's folder (`qwen4-35b-a3b-vision/`):

```sh
hf download Qwen/Qwen4-35B-A3B --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  model.safetensors.index.json model-00031-of-00033.safetensors model-00032-of-00033.safetensors \
  model-00033-of-00033.safetensors --local-dir /models/qwen4-official-mtp
/opt/b70/vllm-qwen4/venv/bin/python scripts/quant_qwen4_mtp.py /models/qwen4-official-mtp \
  /models/qwen4-35b-a3b-mtp1208-w4a16-g128 /models/Qwen4-35B-A3B-W4A16-G128-FP8PLE
```

- `quant_qwen4_mtp.py` rounds the MTP layer's 768 expert projections to symmetric int4, group 128, and writes them
  in the checkpoint's own packing (`qweight`, `qzeros`, `scales`). Everything else in the layer stays BF16. The
  folder is 0.49 GiB against 1.6 GiB of BF16.
- It reads both layouts: Qwen's stacked tensors (`experts.gate_up_proj`, gate rows first) and the per-expert tensors
  the checkpoint uses. The third argument is where `config.json` and the tokenizer files come from.
- The folder's `quantization_config` names a block that matches nothing and lists only `mlp.experts` in
  `extra_config`, so vLLM treats the routed experts as int4 and nothing else.
- Pass the folder as `"model"` in `--speculative-config`. Stock vLLM main loads a draft folder with its own
  quantization config; the input embeddings and output head come from the target.

## Effort names

The checkpoint's encoder accepts `reasoning_effort` `off`, `low`, `high` and `xhigh` only (vLLM maps `none` to
off). `medium`, `minimal` and `max` get HTTP 400, and so does `enable_thinking: false` together with any effort.
Agent clients send those. We apply
[Vcvzgbzz's `encoder_effort_aliases.py`](https://github.com/Vcvzgbzz/qwen4-35b-3Ab-b70-cookbook/blob/3aae605882ca140616bfc7ff2a14d8c15ef7e8ad/patches/encoder_effort_aliases.py)
to `encoding_qwen4.py` in the model folder and in the draft folder. It maps `medium` to `high`, `minimal` to `low`,
`max` to `xhigh`, and lets an explicit `enable_thinking` win. Re-apply it after re-downloading the checkpoint.

Qwen's recommended sampling is temperature 1.0, top_p 0.95, top_k 20 with thinking, and 0.7 / 0.8 / 20 with
presence penalty 1.5 without.

## What differs from the archived 10-stream config

The 10-stream recipe is archived: we stopped running it on 2026-12-13. This table is for readers who have its page open.

| | archived [10-stream recipe](../../qwen4-35b-a3b/README.md) | this recipe |
|---|---|---|
| launcher | its `serve/serve-qwen4.sh` | `serve/serve-qwen4-vision.sh` |
| flags | its `serve/qwen4.extra.example` | `serve/qwen4-vision.extra.example` |
| image input | off (`--language-model-only`) | on; the checkpoint's BF16 vision tower takes 0.83 GiB |
| streams, per-request limit | 10, 131k | 4, 850k |
| KV pool | 999,762 tokens | 936,175 tokens |
| draft tokens | 2 | 4, with a trimmed draft vocabulary |
| recurrent state | 16-bit | float32, the model config's own value |
| KV offload to a drive | no | yes, optional |

## Set it up

With the engine built, the base patch applied, the checkpoint downloaded and the draft folder made (the sections
above), two more patches go on top of `patch_qwen4_b70.py`. Apply them once, from this recipe's folder, with the engine
venv's Python; each is idempotent and exits non-zero if an anchor moved:

```sh
/opt/b70/vllm-qwen4/venv/bin/python patches/patch_qwen4_drafttrim.py /opt/b70/vllm-qwen4/src/vllm
/opt/b70/vllm-qwen4/venv/bin/python patches/patch_offload_tailscan.py /opt/b70/vllm-qwen4/src/vllm
```

| patch | switch | what it does |
|---|---|---|
| `patches/patch_qwen4_drafttrim.py` | `B70_DRAFT_VOCAB=98304` (the launcher sets it) | the MTP draft head scores 98,816 of 248,320 rows. Works with the fp8 output head. Off unless set |
| `patches/patch_offload_tailscan.py` | `B70_OFFLOAD_TAIL_BREAK` (default 1) | stops the per-step rescan of a waiting prompt while its KV is being restored from disk |

Then copy `serve/qwen4-vision.extra.example` to `serve/qwen4-vision.extra`, set the draft head path in it, and
start it from the recipe folder:

```sh
VENV=/opt/b70/vllm-qwen4 MODEL=/models/Qwen4-35B-A3B-W4A16-G128-FP8PLE sh serve/serve-qwen4-vision.sh 8000
```

The launcher sets the three base-patch switches (`EMBED_UVA`, `LMHEAD_FP8`, `PLE_CACHE`, all on by default), the int4 backend (`INT4_BACKEND`, default `w4a16`), image input left on, 4 streams, the trim switch and the offload helpers.
The flags are those of the seat we measured; the launcher with our paths turned into variables has not itself
been run, so check it with the benches below.

What the example flags set, and why:

| flag | why |
|---|---|
| `--max-model-len 850000` | `--max-model-len` is the only per-request cap: the pool is shared, so one stream may use almost all 936,175 tokens. About 80k stays free for a second small request |
| graph sizes `[1,2,4,5,8,10,15,20]` | multiples of streams × (1 + drafts) |
| MTP, 4 draft tokens | fastest of 3 and 4 on a real coding session ([RESULTS.md](RESULTS.md)) |
| `--mamba-ssm-cache-dtype float32` | 16-bit state adds 48,448 tokens of pool and no speed; we took the model's default here |
| `--limit-mm-per-prompt {"image":16,"video":4}` | image input is tested; video is enabled and not tested |
| `--kv-offloading-size 7` + `--kv-transfer-config ...` | KV offload, next section |

## Audio input (optional)

The seat we run also hears: a frozen Qwen3-Omni audio encoder and a projector we trained, served by a plug-in in
`serve/vllm_qwen4_ears/` with the flags in `serve/qwen4-ears.extra.example` (the table above plus the plug-in
class, 16 audio clips per prompt and a 700k limit, because the encoder costs about 200k tokens of KV pool). Start
the launcher with `EARS_ADAPTER=<adapter folder>`. [EARS.md](EARS.md) has the training, the data and the serving
steps; the adapter weights are not published.

## KV offload to a drive (optional)

Without it, a context pushed off the card is recomputed the next time it is used: 212 s for 736k tokens. The
example flags turn on vLLM's native offload in tiered mode: a 7 GiB RAM tier in `/dev/shm`, then plain files.

1. Mount a drive you can wear out at `/kvcache` in the container (or set `KV_DIR`). A cheap SATA SSD is enough;
   ours reads 523 MB/s. It writes about 7 KB per token on every prefill.
2. Give the container at least 8 GiB of `/dev/shm`. The RAM tier must be larger than the largest context you want
   restored: 7 GiB covers 850k tokens (about 5.7 GiB).
3. When the folder exists, the launcher starts `scripts/kv-janitor.sh` (deletes oldest-written files above 24 GiB)
   and `scripts/kv-shm-clean.sh` (frees the RAM tier when the engine exits).

To run without offload, delete `--kv-offloading-size`, `--kv-offloading-backend` and `--kv-transfer-config` from
the `.extra`. [PITFALLS.md](PITFALLS.md#kv-offload-to-a-drive) has what broke on the way.

## Check it

With the server up, from this recipe's folder with the engine venv's Python:

```sh
python bench/kvsanity.py --model qwen4 --base http://localhost:8000   # normal text or broken text
python bench/needle.py needles 200000 400000                          # 8 hidden notes at depth
python bench/needle.py second 675000                                  # a large session, newcomers, then the large one again
sh bench/snap.sh                                                      # engine counters: decode speed, draft acceptance
```
