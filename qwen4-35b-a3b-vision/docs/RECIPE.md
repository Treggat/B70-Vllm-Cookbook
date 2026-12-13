# Recipe: the Qwen4-35B-A3B main-agent seat, step by step

[← recipe page](../README.md)

This seat shares its engine, checkpoint, base patch and draft head with the
[10-stream Qwen4 recipe](../../qwen4-35b-a3b/README.md) (archived on 2026-12-13; its build steps are still current). Build those first, following
[its RECIPE.md](../../qwen4-35b-a3b/docs/RECIPE.md): vLLM main at `0b77a0f7` for XPU in its own venv,
`patches/patch_qwen4_b70.py` applied, the int4 checkpoint downloaded, and Qwen's MTP head made int4 with
`scripts/quant_qwen4_mtp.py`. This page covers what the main-agent seat adds.

## What differs from the 10-stream config

| | [10-stream recipe](../../qwen4-35b-a3b/README.md) | this recipe |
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

Two more patches on top of the 10-stream recipe's `patch_qwen4_b70.py`. Apply them once, from this recipe's folder, with the engine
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

The launcher is the 10-stream recipe's with image input left on, 4 streams, the trim switch and the offload helpers.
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

With the server up, from this recipe's folder with the engine venv's Python (`kvsanity.py` is the 10-stream
recipe's):

```sh
python ../qwen4-35b-a3b/bench/kvsanity.py --model qwen4 --base http://localhost:8000   # normal text or broken text
python bench/needle.py needles 200000 400000                          # 8 hidden notes at depth
python bench/needle.py second 675000                                  # a large session, newcomers, then the large one again
sh bench/snap.sh                                                      # engine counters: decode speed, draft acceptance
```
