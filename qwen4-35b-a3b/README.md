# Qwen4-35B-A3B on one Intel Arc Pro B70 (vLLM main, XPU)

[← B70 vLLM Cookbook](../README.md)

A recipe for serving Alibaba's **Qwen4-35B-A3B** (a multimodal MoE with about 3B active parameters, a hybrid of
Gated DeltaNet and sparse attention, and a 20B-parameter n-gram embedding table) on **one Arc Pro B70 (32 GB)**, at
**10 concurrent streams with 100k tokens of context each**.

- **A KV pool of 1 million tokens.** Stock flags leave 512k. A 16-bit recurrent state, the input embeddings in host
  RAM, an fp8 output head and an int4 draft layer take it to 1,054,860.
- **An int4 MTP draft layer** built from Qwen's updated 2026-12-08 MTP weights, in the same packing as the
  checkpoint's experts. vLLM loads it as its own folder with no patch.
- **A row cache in front of the on-disk n-gram table**, worth +9% at 10 streams for 512 MiB of host RAM.
- **Where a decode step goes** on this card: the engine waits on the host, not on the GPU.

We serve it as the model behind our coding agents on the second card of a two-B70 box, where it replaced
[Nemotron 3.5 Lightning](../nemotron-3.5-lightning/README.md) on 2026-12-12. It scores higher on our graded
questions and holds its speed behind long prompts. It is about half as fast as Nemotron on short prompts, which we
accepted.

For one fast stream with deeper drafts and a 262k window, see
[Vcvzgbzz's Qwen4 cookbook](https://github.com/Vcvzgbzz/qwen4-35b-3Ab-b70-cookbook), tuned on the same card. The
two recipes share findings: the MTP head swap and the effort-name patch here are theirs.

This page covers:

- serving: the engine, the checkpoint, the patch, the draft layer, the flags ([docs/RECIPE.md](docs/RECIPE.md))
- every measurement, the profile, and what we tried and dropped ([docs/RESULTS.md](docs/RESULTS.md))
- what to watch for ([docs/PITFALLS.md](docs/PITFALLS.md))
- a second config for one large conversation: 4 streams, image input, 850k tokens per request and KV offload to an
  SSD ([docs/VISION-SEAT.md](docs/VISION-SEAT.md))

## Results

vLLM main at `0b77a0f7` (reports `0.1.dev1+g0b77a0f7d`), one B70, 10 streams, 131k context limit, 2026-12-11.
Routed experts int4 (AutoRound, group 128), everything else BF16 except the fp8 output head and the fp8 n-gram
table; nvfp4 KV cache; prefix caching on. Single runs: read differences under 5% as noise. Every number and its raw
file is in [docs/RESULTS.md](docs/RESULTS.md).

### The config we run, against the alternatives

| config | KV pool | context per stream at 10 | short prompts, 1 / 4 / 10 streams |
|---|---|---|---|
| stock flags, MTP-1 (shipped head) | 512,372 tokens | 51k | 87.5 / 228.1 / 430.7 t/s |
| all memory steps, MTP-1 (shipped head) | 1,054,860 | 105k | 93.7 / 268.3 / 450.4 t/s |
| the same with the n-gram row cache | 1,054,860 | 105k | 92.8 / 272.4 / 490.8 t/s |
| **MTP-2, 12-08 head (what we run)** | **999,762** | **100k** | **109.6 / 333.8 / 547.0 t/s** |
| MTP-3, 12-08 head | 960,037 | 96k | 123.2 / 339.3 / 522.1 t/s |
| Nemotron 3.5 Lightning at 16 streams (from its own page) | 1,827,858 | 114k | 220.9 / 550.8 / 1,114.4 t/s (1 / 4 / 16) |

"Short prompts" is one coding prompt per stream (an ISO date parser with tests, 600 output tokens, thinking off,
temperature 0.7), summed over streams, from [`bench/speed.py`](bench/speed.py). Nemotron's row is from a different
harness and day.

### Behind long prompts

Each stream reads a distinct chunk of source code cold, then sends a follow-up turn on the cached prefix
([`bench/depth.py`](bench/depth.py)). Decode is measured after the first byte. Measured at
`--gpu-memory-utilization 0.97` (pool 1,040,440); we run 0.96.

| streams | prompt size | cold read, time to first token | follow-up, time to first token | follow-up decode per stream |
|---|---|---|---|---|
| 4 | 45-53k | 20-73 s | 0.3-0.4 s | 66.3-77.8 t/s |
| 10 | 42-48k | 23-246 s | 0.5-0.9 s | 40.6-48.1 t/s |
| 10 | 79-95k | 32-320 s | 0.5-0.9 s | 39.0-44.6 t/s |

### Quality

Measured on the MTP-1 config with the shipped head. The draft settings change speed, not what the target model
answers, but we did not re-run these on the MTP-2 config.

| test | Qwen4-35B-A3B | Nemotron 3.5 Lightning (its own page) |
|---|---|---|
| graded, 700 items (GSM8K, MATH-500, MMLU, CSQA), thinking on, 4,000-token cap | **625** | 540-543 without a thinking budget, 557-567 with one |
| made-up answers about things that don't exist | **0/80** | 3/80 |
| tool results misreported in the final report | 3/48 | **0/48** |
| invented numbers nobody measured | 0/40 | 0/40 |
| loops / 200 held-out prompts | 2 | **0** |
| multi-turn streaming tool calls, format faults | 0 in 52 calls | 0-1 in about 170 |

Read it like this:

- **Context:** 100k per stream at 10 streams needs every memory step on this page. The draft depth is the trade:
  each extra draft token costs 40k to 55k of pool.
- **Speed:** MTP-2 with the 12-08 head is the best fit at 10 streams. With the shipped head, MTP-2 lost to MTP-1
  past one stream.
- **Depth:** a follow-up turn behind 79-95k of context decodes at 39-45 t/s per stream with 10 streams running, and
  starts in under a second.
- **Cold reads are the weak spot.** Ten fresh 90k prompts at once take over five minutes, and the streams that
  start writing first crawl until the others finish reading.
- **The two flagged results need a second look.** Two of the three misreported tool results are the model noticing
  that the test's simulated tools return the same text for every command and refusing to trust them. Both "loops"
  are thinking runs that hit the token cap with no answer, not repeated text.
- **One engine crash in a one-hour soak**, cause unknown ([docs/RESULTS.md](docs/RESULTS.md#soak)).

### The vision seat: 4 streams, images, 850k per request

A second config of the same engine and checkpoint, measured 2026-12-12: image input on, 4 streams, a request of up
to 850,000 tokens on a 936,175-token pool, 4 draft tokens, and KV offload to a SATA SSD. Single runs. The setup,
every table and its raw file are in [docs/VISION-SEAT.md](docs/VISION-SEAT.md).

| measure | result |
|---|---|
| decode, one stream, real agent session writing code | 124 t/s (2.70 of 4 draft tokens accepted per step) |
| decode, one stream, real session of discussion and reasoning | 92 t/s (1.79 accepted per step) |
| decode, one stream, five UI screenshots described | 105 t/s |
| eight hidden notes found at 216k / 434k / 736k tokens | 8 of 8 each |
| next turn behind 4 × 172-186k of context | 73-80 t/s per stream, first token in 0.5-0.7 s |
| a 735,964-token context used again after it was pushed off the card | restored in 6.2 s; 212 s to recompute |
| the same context after an engine restart | restored in 17.8 s; 217 s to recompute |
| graded questions | 615 of 700 (87.9%) |

## Quick start

Run these from this folder (`qwen4-35b-a3b/`) on a Linux box with a B70 and the Level Zero runtime.

```sh
# 1. vLLM main for XPU in its own venv, then the patch (docs/RECIPE.md has the build)
VLLM_SRC=/opt/b70/vllm-qwen4/src/vllm /opt/b70/vllm-qwen4/venv/bin/python patches/patch_qwen4_b70.py

# 2. the checkpoint (43 GB, of which 19 GiB is the fp8 n-gram table that stays on disk)
hf download chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-FP8PLE --local-dir /models/Qwen4-35B-A3B-W4A16-G128-FP8PLE

# 3. the draft layer: Qwen's 12-08 MTP weights (three shards, 9.75 GB), made int4
hf download Qwen/Qwen4-35B-A3B --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  model.safetensors.index.json model-00031-of-00033.safetensors model-00032-of-00033.safetensors \
  model-00033-of-00033.safetensors --local-dir /models/qwen4-official-mtp
/opt/b70/vllm-qwen4/venv/bin/python scripts/quant_qwen4_mtp.py /models/qwen4-official-mtp \
  /models/qwen4-35b-a3b-mtp1208-w4a16-g128 /models/Qwen4-35B-A3B-W4A16-G128-FP8PLE

# 4. serve
cp serve/qwen4.extra.example serve/qwen4.extra
VENV=/opt/b70/vllm-qwen4 MODEL=/models/Qwen4-35B-A3B-W4A16-G128-FP8PLE CARD=0 sh serve/serve-qwen4.sh 8000

# 5. check it before trusting it
python bench/kvsanity.py --model qwen4 --base http://localhost:8000
python ../gpt-oss-20b/bench/tool_flow.py http://localhost:8000 qwen4 --sessions 10 --turns 8
python bench/speed.py 1,4,10
```

The first load takes about 4 to 5 minutes (Triton kernels and graph capture). If your draft folder is somewhere
else, change the path in `serve/qwen4.extra`. Thinking is on by default; `reasoning_effort` takes `none`, `low`,
`high` and `xhigh`, and other names need the effort patch in [docs/RECIPE.md](docs/RECIPE.md#effort-names).

## Layout

| path | what |
|---|---|
| `serve/serve-qwen4.sh` | launcher: venv, card, stream count, the patch switches and the compile cache as variables |
| `serve/qwen4.extra.example` | the flags for graphs, nvfp4 KV, prefix caching, MTP-2 with the int4 head, 16-bit state, embeddings in host RAM (copy to `qwen4.extra`) |
| `patches/patch_qwen4_b70.py` | patches a vLLM main checkout: embeddings through the host-RAM offloader, fp8 output head, and the n-gram row cache; each is off unless its variable is set |
| `patches/LICENSE-riceharvest` | license of the fp8 output head helper inside the patch |
| `scripts/quant_qwen4_mtp.py` | makes the MTP layer's routed experts int4 (group 128, the checkpoint's packing) from either tensor layout |
| `bench/speed.py` | short-prompt decode at N streams |
| `bench/depth.py` | long distinct prompts read cold, then a follow-up turn on the cached prefix |
| `bench/kvsanity.py` | sane-or-broken check: tells normal text from the degenerate text a broken cache format produces |
| `serve/serve-qwen4-vision.sh`, `serve/qwen4-vision.extra.example` | the vision seat: launcher with image input, 4 streams, the draft trim switch and the offload helpers; its flags (copy to `qwen4-vision.extra`) |
| `patches/patch_qwen4_drafttrim.py` | the MTP draft head scores a trimmed vocabulary, working with the fp8 output head; off unless `B70_DRAFT_VOCAB` is set |
| `patches/patch_offload_tailscan.py` | stops the scheduler's per-step lookup rescan while a KV restore is in flight |
| `scripts/kv-janitor.sh`, `scripts/kv-shm-clean.sh` | size cap for the KV offload folder; frees the offload RAM tier when the engine exits |
| `bench/needle.py` | eight hidden notes at depth, and a second request arriving during a large session |
| `bench/snap.sh` | one line of engine counters: decode speed and draft acceptance over any interval |
| `docs/VISION-SEAT.md` | the vision seat: setup, flags, KV offload and every measurement |
| `results/2026-12-12/` | the vision seat: `speed/` (sweeps, depth, real sessions), `offload/` (needles, restores, profiles), `bakeoff/` (summaries) |
| `results/2026-12-11/` | pool ladder, draft sweeps, n-gram table modes, depth runs, checks, graded and honesty summaries, the soak |

## Credits

- **[Alibaba Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B)** for Qwen4-35B-A3B and its MTP layer.
- **[chwar102145](https://huggingface.co/chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-FP8PLE)** for the AutoRound
  int4 checkpoint with the fp8 n-gram table, built and measured on an Arc Pro B70, and for documenting which vLLM
  changes XPU needs.
- **[Vcvzgbzz/qwen4-35b-3Ab-b70-cookbook](https://github.com/Vcvzgbzz/qwen4-35b-3Ab-b70-cookbook)** (MIT) for
  finding that the 12-08 MTP head is worth swapping in, for the effort-name patch we apply, for the stock fp8
  head flag we have not switched to yet, and for the draft vocabulary trim and the state-precision finding used on
  the vision seat (our trim patch is a rewrite for the fp8 output head).
- **[riceharvest/b70-qwen38-cookbook](https://github.com/riceharvest/b70-qwen38-cookbook)** (MIT) for the fp8 output
  head helper inside `patches/patch_qwen4_b70.py`, and for the embeddings-in-host-RAM idea.
- **[vLLM](https://github.com/vllm-project/vllm)** (Apache-2.0) for the Qwen4 XPU backend, the nvfp4 KV cache, the
  MTP drafter and the on-disk n-gram table.
- **[Intel AutoRound](https://github.com/intel/auto-round)** for the quantizer behind the checkpoint.
- Eval sets: [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500),
  [MMLU](https://huggingface.co/datasets/cais/mmlu), [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa),
  and Liquid AI's [antidoom-mix-v1.0](https://huggingface.co/datasets/LiquidAI/antidoom-mix-v1.0) for the loop test.
- **Claude** (Anthropic, through Claude Code): brought the model up, ported the patches, wrote the converter and the
  row cache, ran every measurement, judged the vision seat's honesty sets and wrote this page.

## License

Our code and docs: MIT ([LICENSE](../LICENSE)). The fp8 output head helper inside `patches/patch_qwen4_b70.py` is
riceharvest's (MIT, `patches/LICENSE-riceharvest`). The model, the quantized checkpoint and the MTP layer are
Apache-2.0; read the model cards before you use them.
