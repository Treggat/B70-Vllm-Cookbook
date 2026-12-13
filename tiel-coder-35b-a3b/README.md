# Tiel-Coder 35B-A3B on one Intel Arc Pro B70 (vLLM 0.32 XPU, tested and not adopted)

[← B70 vLLM Cookbook](../README.md)

**Tiel-Coder 35B-A3B** (the Ornith 1.5 35B-A3B weights with another chat template: a Qwen3.6-35B-A3B class MoE,
256 experts, top-8, about 3B active, 30 of its 40 layers Gated DeltaNet) on **one Arc Pro B70 (32 GB)** at
**16 concurrent streams with 108k tokens of context each**.

**We do not serve this model.** We put it behind our coding agents on 2026-11-27 in place of
[Nemotron 3.5 Lightning](../nemotron-3.5-lightning/README.md), and withdrew it about an hour later the same morning.
Nemotron went back. With real agent prompts of 40k to 70k tokens and 2 to 4 requests running, it decoded at 13 to 19
t/s per stream, where our short-prompt tests had said about 110 t/s per stream at 4 streams. It scores higher than
Nemotron on our graded questions (85.9% against 77.9%), but the speed at depth was not usable. The live figures are in
[docs/RESULTS.md](docs/RESULTS.md#depth-why-we-withdrew-it). The page is here so the next person with a B70 can reuse
the patch, the kernel and the benches, and knows to test at real depth first.

What is in it (all of it works; the config as a whole is what we withdrew):

- **A 4-bit KV cache that works with a drafter.** vLLM 0.32's TurboQuant cache nearly doubles the context pool, but
  with a drafter inside XPU graphs it wrote garbage. [`patches/patch_tq_spec_decode.py`](patches/patch_tq_spec_decode.py)
  fixes that.
- **An int4 MoE expert kernel for small decode steps**, [`kernels/moe_int4_gemv2.sycl`](kernels/moe_int4_gemv2.sycl),
  faster than the stock grouped GEMM up to 64 rows per step (four streams with a one-token drafter).
- **An int4 drafter** made from the checkpoint's own MTP head, the embedding table in host RAM and an fp8 output
  head, all three to leave more of the card for context.
- **A standalone kernel bench and a sane-or-broken check**, so a kernel or cache change costs a minute to test
  instead of a five-minute model load.

## Results

vLLM 0.32.0 (XPU), one B70, 16 streams, 131k context limit, 2026-11-26 and 2026-11-27. Experts W4A16 (GPTQ int4,
group 128), everything else BF16 except the fp8 output head; MTP-1 drafter with int4 experts; TurboQuant 4-bit KV
cache. Single runs: read differences under 5% as noise. Every number and its raw file is in
[docs/RESULTS.md](docs/RESULTS.md).

### Short prompts against real depth

| | short-prompt test | live agent traffic |
|---|---|---|
| prompt size | a few hundred tokens | 40k to 70k tokens (37k to 65k cached) |
| decode per stream | 110.7 t/s at 4 streams (442.7 summed) | 13 to 19 t/s with 2 to 4 requests running |

Raw files: `results/2026-11-27/speed/code-tq4kv-mtp1-fixed.json` and
[`results/2026-11-27/depth/live-traffic.txt`](results/2026-11-27/depth/live-traffic.txt). The live figures were copied
on the day from our router's log during real use; they are not a controlled bench and the logs are not kept. Our reading
is that TurboQuant decode cost grows with context length and that MTP-1 doubles the attention work per step with our
patch; we have not tested either. Open and untried: a fast 4-bit decode kernel, and a depth test of the fp8 KV config.

### The config we tested, against the alternatives

| config | KV pool | context per stream at 16 | code, 1 / 4 / 16 streams | graded, of 700 |
|---|---|---|---|---|
| **4-bit KV, MTP-1 drafter, patched (the config we withdrew)** | **1,729,511 tokens** | **108k** | **178.0 / 442.7 / 912.2 t/s** | **601** |
| fp8 KV, MTP-1 drafter | 992,142 | 62k | 189.8 / 465.4 / 984.4 t/s | 602 |
| fp8 KV, MTP-3 drafter | 912,330 | 57k | 203.6 / 512.4 / 1,102.7 t/s | 601 |
| 4-bit KV, MTP-1 drafter, unpatched | 1,732,707 | 108k | output is garbage | 6 |
| Nemotron 3.5 Lightning (from its own page) | 1,827,858 | 114k | 220.9 / 550.8 / 1,114.4 t/s | 545 |

"Code" is one coding prompt per stream (a date parser with tests, 700 output tokens, temperature 0.7), summed over
streams, from our bake-off harness. Nemotron's row is from a different day.

Read it like this:

- **The 4-bit cache buys context, not speed.** The fp8 cache leaves 57k to 62k per stream; in a real agent job 22 of
  645 requests were between 50k and 100k tokens. Whether the fp8 config holds its speed at that depth is untested.
- **It costs 5 to 7% of speed against fp8 with the same drafter**, and small slips on our other tests that all point
  the same way (see [the quality table](docs/RESULTS.md#quality)). Graded accuracy did not move.
- **MTP-3 is faster on code and slower on prose**, and its pool with the 4-bit cache is 92.7k per stream, under our
  100k target. We chose MTP-1.
- **Never run the 4-bit cache with a drafter and graphs without the patch.** It loads, answers a one-word question
  correctly and benchmarks well, while writing nonsense on anything longer. Run [`bench/kvsanity.py`](bench/kvsanity.py)
  after every change.

### The expert kernel

Microseconds per layer (gate_up + down expert passes) from [`bench/gemv_bench.py`](bench/gemv_bench.py), drafter-like
routing, no model load. Raw: [`results/2026-11-27/kernel-bench/`](results/2026-11-27/kernel-bench/).

| rows per step | streams (MTP-1) | stock CUTLASS | riceharvest GEMV | ours |
|---|---|---|---|---|
| 16 | 1 | 93.2 | 61.4 | 47.0 |
| 32 | 2 | 125.8 | 106.7 | 87.6 |
| 64 | 4 | 177.2 | 201.1 | 152.1 |
| 256 | 16 | 416.4 | 718.1 | 426.2 |

In the server it is worth +5% at one stream and +4% at four over riceharvest's kernel
(189.8 / 465.4 t/s against 180.2 / 448.4). At 16 streams it ties the stock kernel at best, so steps above 64 rows
stay on CUTLASS. The design and the dead ends are in [docs/RESULTS.md](docs/RESULTS.md#the-expert-kernel).

## Quick start

You need the cookbook's vLLM 0.32 XPU venv ([`../qwen38-709l/scripts/build_venv.sh`](../qwen38-709l/scripts/build_venv.sh))
with the stock attention library, an `icpx` 2026 compiler for the kernel, and about 24 GB of disk for the weights.
[docs/RECIPE.md](docs/RECIPE.md) has every step; in short:

1. Download [arcitech-psp/Tiel-Coder-35B-A3B-W4A16-GPTQ-XPU-MTP](https://huggingface.co/arcitech-psp/Tiel-Coder-35B-A3B-W4A16-GPTQ-XPU-MTP).
2. Make the int4 drafter folder with [`scripts/quant_tiel_mtp.py`](scripts/quant_tiel_mtp.py).
3. Apply the six patches in [`patches/`](patches/) to a copy of the engine.
4. Build the kernel with [`kernels/build.py`](kernels/build.py).
5. Start [`serve/serve-tiel.sh`](serve/serve-tiel.sh), then run [`bench/kvsanity.py`](bench/kvsanity.py).

Send temperature 0.6, top_p 0.95, top_k 20. Thinking is on by default: give replies room, or turn it off per
request with `chat_template_kwargs: {"enable_thinking": false}`.

## Layout

| path | what |
|---|---|
| [`docs/RECIPE.md`](docs/RECIPE.md) | build, patch and serve, step by step |
| [`docs/RESULTS.md`](docs/RESULTS.md) | every measurement with its conditions and raw file |
| [`docs/PITFALLS.md`](docs/PITFALLS.md) | what broke |
| [`patches/patch_tq_spec_decode.py`](patches/patch_tq_spec_decode.py) | ours: TurboQuant KV cache correct with a drafter in graphs |
| [`patches/patch_moe_gemv2.py`](patches/patch_moe_gemv2.py) | ours: routes small decode steps to our expert kernel by row count |
| [`patches/patch_draft_own_quant.py`](patches/patch_draft_own_quant.py) | ours: lets the MTP drafter load with its own quantization config |
| [`patches/riceharvest/`](patches/riceharvest/) | riceharvest's embedding offload, fp8 output head and expert GEMV dispatch as we applied them (paths made a variable), with their license |
| [`kernels/`](kernels/) | `moe_int4_gemv2.sycl`, our expert kernel, and `build.py` |
| [`scripts/quant_tiel_mtp.py`](scripts/quant_tiel_mtp.py) | makes the int4 drafter folder from the checkpoint's MTP head |
| [`serve/serve-tiel.sh`](serve/serve-tiel.sh) | the launcher: every flag and variable of the config we tested |
| [`bench/`](bench/) | `gemv_bench.py` (kernel bench, no model load), `kvsanity.py` (sane-or-broken check), `speed.py` (essay speed) |
| [`results/`](results/) | raw files, by date: `2026-11-26/` (`bakeoff/`, `quality/`, `speed/`), `2026-11-27/` (`depth/live-traffic.txt`, `kernel-bench/`, `kv-cache/`, `quality/`, `speed/`) |

## Credits

- **[arcitech-psp](https://huggingface.co/arcitech-psp)** for the B70 build of the model (GPTQ int4 experts, MTP head
  included) and for showing it runs on this card.
- **[ornith-ai](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B)** for the weights, and
  **[Qwen](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)** for the architecture.
- **[riceharvest](https://github.com/riceharvest/b70-qwen38-cookbook)** for the decode-size int4 expert GEMV our
  kernel started from, and for the embedding-offload and fp8 output head patches (commit `54f63e1a370b`, MIT).
- **[vLLM](https://github.com/vllm-project/vllm)** and Intel's XPU kernels, including the TurboQuant KV cache backend.

## License

Our code and docs: MIT ([LICENSE](../LICENSE)). The files in `patches/riceharvest/` are riceharvest's, MIT, with
their license beside them. The model keeps its own license (MIT, per its model card).
