# Tiel-Coder 35B-A3B: pitfalls

[← Tiel-Coder page](../README.md)

## Speed

### Short-prompt speed did not survive real depth

We served the 4-bit KV config for about an hour on 2026-11-27 and withdrew it. Our tests had said 442.7 t/s summed at
4 streams, 110.7 per stream. With real agent prompts of 40k to 70k tokens and 2 to 4 requests running, decode was 13
to 19 t/s per stream. Every one of our speed tests used a prompt of a few hundred tokens. Benchmark at the context
depth and concurrency your traffic has before you trust a speed number. Figures and conditions:
[RESULTS](RESULTS.md#depth-why-we-withdrew-it).

### The speed of the broken config looks better than the working one

The unpatched 4-bit cache with a drafter measured 1,092.1 t/s at 16 streams on code, against 912.2 t/s once it was
fixed. A speed test alone cannot catch it; see the next pitfall.
[RESULTS](RESULTS.md#broken-output-runs-before-the-patch).

### Our expert kernel stops paying above 64 rows per step

At 256 rows (16 streams with MTP-1) it ties or loses to the stock grouped GEMM, and with skewed routing it loses badly.
Keep steps above 64 rows on the stock kernel (`B70_MOE2_TABLE=32:1,64:63`).
[RESULTS](RESULTS.md#the-expert-kernel).

### Int4 KV on the Triton attention backend was the slowest config

124.1 / 366.5 / 562.8 t/s at 1 / 4 / 16 streams on code, against 203.6 / 512.4 / 1,102.7 for fp8 KV with the same
drafter. We did not check its output and did not use it.

## Correctness

### The 4-bit KV cache wrote garbage with a drafter inside XPU graphs

Graded accuracy was 6 of 700 (601 with the patch); 580 of 700 answers looped. vLLM 0.32's TurboQuant backend sends a
speculative-decoding step down its prefill path, which loops over CPU copies of the sequence lengths in Python. Inside
a captured graph those copies are frozen at capture time, so the replayed graph attends to no cached context.
[`patches/patch_tq_spec_decode.py`](../patches/patch_tq_spec_decode.py) makes every query token its own decode row, with
tensor ops only. Eager mode with a drafter, and graphs without a drafter, were fine. The broken config answers a
one-word question correctly, so a short check passes: run [`bench/kvsanity.py`](../bench/kvsanity.py) quick and heavy
after every change (unpatched it read 5 of 12 on the quick run). `serve/serve-tiel.sh` refuses to start without the
patch.

### Tool calls inside `run_code` use the wrong tool names

In our 72-call probe, 26 to 40 calls were valid, depending on config. The rest called `write`, `edit` or `tools.grep` as
tool names, or wrote code that never calls a tool. With ordinary function calling there were no format faults (0 in 247
calls in the bake-off flow test). [RESULTS](RESULTS.md#quality).

### It makes up answers more often than Nemotron, unless told not to

11 of 80 questions about things that do not exist got a made-up answer; a system line telling it to say when it does
not know brought that to 4 of 80. [RESULTS](RESULTS.md#bake-off-against-nemotron).

### Most scripted tool sessions did not finish on their own

5 of 32 finished within 8 turns in the bake-off flow test; Nemotron finished 18 of 32. We did not read the transcripts.

## Context and memory

### Fewer drafts keep more context: MTP-3 misses the 100k target with the 4-bit cache

The MTP-3 pool with the 4-bit cache was 1,483,623 tokens, 92.7k per stream at 16 streams. MTP-1 gave 108.1k. [RESULTS](RESULTS.md#kv-pools-and-sane-or-broken-checks).

### A pool smaller than your prompts makes streams wait

With the fp8 cache and a 657,084-token pool, 16 streams of 69,000 tokens each ran 5 at a time, with 12 waiting, and the
whole run took 287.0 s. Check the pool line in the startup log against streams x prompt size.

## Building

### The model's attention heads are 256 wide

A vLLM venv built with a head-64-only attention library fails at load with "Paged decode kernel not compiled for this
configuration". Use the stock attention library.

### Patching a hard-linked venv edits every venv that shares the file

Two of our patch scripts refuse to run on a hard-linked file. Copy the file first.

### The expert kernel must be built with the 2026 compiler

A build with `icpx` 2025.3 compiles but will not load, because it links an older SYCL runtime than torch 2.14.0+xpu
ships.

### The engine caps scheduled tokens at 2,048 with MTP

Pass `--max-num-batched-tokens 4096` or raise it, as `serve/serve-tiel.sh` does.

## Using it

### A small `max_tokens` can come back empty

Thinking is on by default, so a small `max_tokens` can be spent entirely on reasoning. Give replies room, or turn
thinking off per request with `chat_template_kwargs: {"enable_thinking": false}`.
