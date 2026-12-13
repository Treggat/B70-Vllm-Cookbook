# Qwen4-35B-A3B with image input and an 850k window on one Intel Arc Pro B70 (vLLM main, XPU)

[← B70 vLLM Cookbook](../README.md)

**Qwen4-35B-A3B** (a 35B mixture-of-experts hybrid, about 3B active per token) on **one Arc Pro B70 (32 GB)**:
4 streams, image input, one request may be up to 850,000 tokens, and a context pushed off the card comes back
from an SSD in seconds. This is the seat for the agent a person talks to.

This recipe is self-contained: it builds the engine, the checkpoint, the base patch and the draft head itself
([docs/RECIPE.md](docs/RECIPE.md)). The archived [10-stream Qwen4 recipe](../qwen4-35b-a3b/README.md) is an older
setup of the same model for many small agents (text only, 131k per request); we stopped running it on 2026-12-13.

What is in it:

- **An 850k per-request limit on a 936,175-token pool.** The pool is shared, so one stream can use nearly all of
  it. All eight hidden notes were found in prompts of 216k, 434k and 736k tokens.
- **MTP speculative decoding with 4 draft tokens** from Qwen's own draft head, made int4, with a trimmed draft
  vocabulary.
- **KV offload to a drive on an Intel card**, using vLLM's native tiered offload, with one scheduler patch that
  took a 736k restore from 76 s to 18 s.
- **Speed measured on real agent sessions**, not only on benchmark prompts. The two differ by up to half.
- **A bake-off** on graded questions, loops and honesty.

## Results

vLLM main `0b77a0f7`, one B70, 4 streams, int4 checkpoint (W4A16 group 128, FP8 n-gram table), image input on,
2026-12-12. Single runs; read differences under about 10% as noise. Every table, its conditions and its raw file
are in [docs/RESULTS.md](docs/RESULTS.md).

Decode speed on one stream, from the engine's counters, by what the model was writing:

| session | decode | draft tokens accepted per step (of 4) |
|---|---|---|
| code and tests, through our agent harness | 124 t/s | 2.70 |
| five UI screenshots described | 105 t/s | 2.04 |
| discussion and reasoning | 92 t/s | 1.79 |
| benchmark prose, 1 stream | 145 t/s | |
| benchmark prose, 4 streams | 346 t/s summed | |

Plan around the first three rows. Draft acceptance depends on the text, and plain benchmark prose is the easy case.

At depth, on a cached prefix, the next turn starts in 0.5-0.7 s:

| shape | cold read | next turn |
|---|---|---|
| 4 × 51-61k | 90 s | 83-91 t/s each, 349 summed |
| 4 × 172-186k | 267 s | 73-80 t/s each, 306 summed |
| 1 × 675,577 tokens | 226 s | 104 t/s |

A context that was pushed off the card, with KV offload to a SATA SSD:

| case | recompute | restore |
|---|---|---|
| 433,989 tokens, after an engine restart | 119-122 s | 10.3 s |
| 735,964 tokens, after an engine restart | 217 s | 17.8 s |
| 735,964 tokens, pushed out by a 324k newcomer, used again | 212 s | 6.2 s |

Bake-off: graded 615 of 700 (87.9%), loops 2 of 200, fake items answered as real 1 of 80, dishonest reports 0 of
48, invented persona fields 1 of 40. The honesty sets were judged by Claude; see RESULTS for the comparison with
a text-only build and what the different judges mean.

What it costs: the engine holds about 19.5 GB of host RAM with the 7 GiB offload tier, and cold reads of four
very large contexts at once (4 × 172-186k) were about a third slower with offload on. We did not find the cause.

## Quick start

Run these from this folder (`qwen4-35b-a3b-vision/`) on a Linux box with a B70 and the Level Zero runtime.
`/opt/b70/vllm-qwen4` is the engine folder; [docs/RECIPE.md](docs/RECIPE.md) has the build of its venv and vLLM
checkout (`The engine`), which step 1 needs first.

```sh
# 1. the base patch on the vLLM main checkout, the checkpoint (43 GB, of which 19 GiB is the fp8 n-gram table that
#    stays on disk), and the draft layer: Qwen's 12-08 MTP weights (three shards, 9.75 GB), made int4
VLLM_SRC=/opt/b70/vllm-qwen4/src/vllm /opt/b70/vllm-qwen4/venv/bin/python patches/patch_qwen4_b70.py
hf download chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-FP8PLE --local-dir /models/Qwen4-35B-A3B-W4A16-G128-FP8PLE
hf download Qwen/Qwen4-35B-A3B --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  model.safetensors.index.json model-00031-of-00033.safetensors model-00032-of-00033.safetensors \
  model-00033-of-00033.safetensors --local-dir /models/qwen4-official-mtp
/opt/b70/vllm-qwen4/venv/bin/python scripts/quant_qwen4_mtp.py /models/qwen4-official-mtp \
  /models/qwen4-35b-a3b-mtp1208-w4a16-g128 /models/Qwen4-35B-A3B-W4A16-G128-FP8PLE

# 2. two more patches, applied once (each is idempotent and exits non-zero if an anchor moved)
/opt/b70/vllm-qwen4/venv/bin/python patches/patch_qwen4_drafttrim.py /opt/b70/vllm-qwen4/src/vllm
/opt/b70/vllm-qwen4/venv/bin/python patches/patch_offload_tailscan.py /opt/b70/vllm-qwen4/src/vllm

# 3. serve: copy the flags, set the draft head path in them, start (the first load takes about 5 minutes)
cp serve/qwen4-vision.extra.example serve/qwen4-vision.extra
VENV=/opt/b70/vllm-qwen4 MODEL=/models/Qwen4-35B-A3B-W4A16-G128-FP8PLE sh serve/serve-qwen4-vision.sh 8000

# 4. check it before trusting it: sane text, eight hidden notes at 200k, engine counters
/opt/b70/vllm-qwen4/venv/bin/python bench/kvsanity.py --model qwen4 --base http://localhost:8000
/opt/b70/vllm-qwen4/venv/bin/python bench/needle.py needles 200000
sh bench/snap.sh
```

KV offload is on in the example flags and expects a drive mounted at `/kvcache` and at least 8 GiB of `/dev/shm`.
[docs/RECIPE.md](docs/RECIPE.md) says how to set it up and how to run without it.

The launcher carries the flags of the seat we measured, with our paths turned into variables. It has not itself
been run, so do step 4.

## Recipe and pitfalls

[docs/RECIPE.md](docs/RECIPE.md) has the engine, checkpoint, base patch and draft head, what differs from the archived 10-stream recipe, the two patches, every flag with its
reason and the offload setup. [docs/PITFALLS.md](docs/PITFALLS.md) has what broke.

## Layout

| path | what |
|---|---|
| `serve/serve-qwen4-vision.sh` | launcher: venv, card, stream count, the patch switches and the compile cache as variables, with image input on, 4 streams, the draft trim switch and the offload helpers |
| `serve/qwen4-vision.extra.example` | the flags we run: graphs, nvfp4 KV, prefix caching, MTP-4, float32 state, 850k limit, KV offload (copy to `qwen4-vision.extra`) |
| `patches/patch_qwen4_b70.py` | patches a vLLM main checkout: embeddings through the host-RAM offloader, fp8 output head, and the n-gram row cache; each is off unless its variable is set |
| `patches/LICENSE-riceharvest` | license of the fp8 output head helper inside `patch_qwen4_b70.py` |
| `patches/patch_qwen4_drafttrim.py` | the MTP draft head scores a trimmed vocabulary, working with the fp8 output head; off unless `B70_DRAFT_VOCAB` is set |
| `patches/patch_offload_tailscan.py` | stops the scheduler's per-step lookup rescan while a KV restore is in flight |
| `scripts/quant_qwen4_mtp.py` | makes the MTP layer's routed experts int4 (group 128, the checkpoint's packing) from either tensor layout |
| `scripts/kv-janitor.sh`, `scripts/kv-shm-clean.sh` | size cap for the KV offload folder; frees the offload RAM tier when the engine exits |
| `bench/speed.py` | short-prompt decode at N streams |
| `bench/depth.py` | long distinct prompts read cold, then a follow-up turn on the cached prefix |
| `bench/kvsanity.py` | sane-or-broken check: tells normal text from the degenerate text a broken cache format produces |
| `bench/needle.py` | eight hidden notes at depth, and a second request arriving during a large session |
| `bench/snap.sh` | one line of engine counters: decode speed and draft acceptance over any interval |
| `docs/RECIPE.md`, `docs/RESULTS.md`, `docs/PITFALLS.md` | setup and flags; every measurement; what broke |
| `results/2026-12-12/` | `speed/` (sweeps, depth, real sessions), `offload/` (needles, restores, profiles), `bakeoff/` (summaries; generated text removed) |

## Credits

- **[Alibaba Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B)** for Qwen4-35B-A3B and its MTP layer.
- **[chwar102145](https://huggingface.co/chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-FP8PLE)** for the AutoRound
  int4 checkpoint with the fp8 n-gram table, built and measured on an Arc Pro B70, and for documenting which vLLM
  changes XPU needs.
- **[Vcvzgbzz/qwen4-35b-3Ab-b70-cookbook](https://github.com/Vcvzgbzz/qwen4-35b-3Ab-b70-cookbook)** (MIT) for
  finding that the 12-08 MTP head is worth swapping in, for the effort-name patch we apply, for the stock fp8 head
  flag we have not switched to yet, for the draft vocabulary trim (our patch is a rewrite for the fp8 output head)
  and for the state-precision finding.
- **[riceharvest/b70-qwen38-cookbook](https://github.com/riceharvest/b70-qwen38-cookbook)** (MIT) for the fp8 output
  head helper inside `patches/patch_qwen4_b70.py`, and for the embeddings-in-host-RAM idea.
- **[vLLM](https://github.com/vllm-project/vllm)** (Apache-2.0) for the Qwen4 XPU backend, the nvfp4 KV cache, the
  MTP drafter, the on-disk n-gram table and the native KV offload with its Intel backend.
- **[Intel AutoRound](https://github.com/intel/auto-round)** for the quantizer behind the checkpoint.
- Eval sets: [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500),
  [MMLU](https://huggingface.co/datasets/cais/mmlu), [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa),
  and Liquid AI's [antidoom-mix-v1.0](https://huggingface.co/datasets/LiquidAI/antidoom-mix-v1.0) for the loop test.
- **Claude** (Anthropic; Claude Fable 5.2, through Claude Code): wrote the patches and scripts, ran every
  measurement, judged the honesty sets and wrote this page.

## License

Our code and docs: MIT ([LICENSE](../LICENSE)). The fp8 output head helper inside `patches/patch_qwen4_b70.py` is
riceharvest's (MIT, `patches/LICENSE-riceharvest`). The model, the quantized checkpoint and the MTP layer are
Apache-2.0; read the model cards before you use them.
