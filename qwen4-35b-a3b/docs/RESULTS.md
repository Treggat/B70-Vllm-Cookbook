# Qwen4-35B-A3B: results

[← recipe page](../README.md)

Every measurement, newest decisions first within each section. One B70, vLLM main at `0b77a0f7`, 2026-12-11, 131k
context limit, routed experts int4 (group 128), nvfp4 KV unless noted, prefix caching on. Single runs; read
differences under 5% as noise. Raw files are in [`../results/2026-12-11/`](../results/2026-12-11/).

Speeds are from [`../../qwen4-35b-a3b-vision/bench/speed.py`](../../qwen4-35b-a3b-vision/bench/speed.py): one coding prompt per stream, 600 output tokens, thinking
off, temperature 0.7, summed over streams. These are short-prompt numbers. The numbers that matter for long agent
turns are in [Behind long prompts](#behind-long-prompts).

## Draft depth and the 12-08 head

Qwen's 2026-12-08 MTP layer, int4, on the full memory config with the n-gram row cache
(`draft-sweep-1208-head.out`; two speed passes per config, the second shown):

| draft tokens | 1 stream | 4 streams | 10 streams | KV pool | accepted, by draft position |
|---|---|---|---|---|---|
| 1 | 95.0 t/s | 281.8 | 498.1 | 1,054,860 | 8,544 of 9,496 |
| **2** | **109.6** | **333.8** | **547.0** | **999,762** | 6,012 and 5,209 of 6,832 |
| 3 | 123.2 | 339.3 | 522.1 | 960,037 | 4,864, 4,137 and 3,505 of 5,551 |

- We run 2: fastest at 10 streams, within 2% of the best at 4, and the pool still holds 100k per stream.
- The second position is accepted 76% of the time and the third 63%. With the head the checkpoint ships, those were
  56% and 26% (next table), and MTP-2 lost to MTP-1 past one stream (`mtp2-old-head.out`: 86.4 / 222.8 / 364.1
  t/s, first pass).
- At `--gpu-memory-utilization 0.97` the MTP-2 pool is 1,040,440 (`final-mtp2-1208-util097.out`:
  114.0 / 317.1 / 542.6 t/s).

The shipped head, stock flags (`--gpu-memory-utilization 0.93`, BF16 draft layer, float32 state;
`draft-sweep-stock.out`), at 1 / 4 / 8 / 10 streams:

| draft tokens | 1 | 4 | 8 | 10 | KV pool |
|---|---|---|---|---|---|
| 1 | 87.5 t/s | 228.1 | 386.6 | 430.7 | 512,372 |
| 2 | 97.7 | 262.4 | 365.3 | 419.0 | 474,423 |
| 3 | 91.2 | 223.2 | 330.3 | 362.8 | 445,377 |
| 5 | 81.1 | 182.8 | 237.8 | 217.5 | 395,599 |
| 10 | 55.9 | 114.3 | 120.6 | 113.8 | 292,984 |

- Acceptance with the shipped head, from the same file's counters: about 90%, 56%, 26%, 8% and 2% by position.
- Every draft token costs pool, because the engine keeps state per draft position.
- At 5 and 10 draft tokens with 8 to 10 streams, time to first token rose to 18-38 s: requests queued behind each
  other.

## The pool ladder

MTP-1 with the shipped head, each step on top of the one before:

| step | KV pool | 1 / 4 / 10 streams | raw file |
|---|---|---|---|
| stock, `--gpu-memory-utilization 0.93` | 512,372 | 87.5 / 228.1 / 430.7 t/s | `draft-sweep-stock.out` |
| utilization 0.96 | 621,102 | 87.6 / 247.0 / 425.9 | `pool-1-util096.out` |
| `--mamba-ssm-cache-dtype bfloat16` | 727,180 | 85.7 / 246.4 / 433.1 | `pool-2-bf16-state.out` |
| embeddings in host RAM + fp8 output head | 914,810 | 93.7 / 261.4 / 437.7 | `pool-3-embed-host-fp8-head.out` |
| int4 draft layer | 1,054,860 | 93.7 / 268.3 / 450.4 | `pool-4-int4-mtp.out` |

- Weights on the card went from 22.74 GiB to 20.21 GiB, and the cache from 5.5 GiB to 7.97 GiB. One GiB of cache
  holds about 132k tokens with the 16-bit state and 113k with float32.
- `--mamba-ssm-cache-dtype fp8` is refused by the Triton backend on XPU; `bfloat16` is the smallest it takes. The
  model config asks for float32, so this departs from the default. The sanity, graded and honesty runs below were
  all made with it.
- Prefix caching costs no pool per token. `--mamba-block-size` is overridden when prefix caching is on.
- `--max-num-batched-tokens 8192` takes about 0.35 GiB more working memory than 4096; we first mistook that for a
  cost of prefix caching.

## The n-gram table

Where the 19 GiB table is read from, on the 1M-pool MTP-1 config:

| table | 1 / 4 / 10 streams | host RAM | raw file |
|---|---|---|---|
| on disk, one read per row (stock) | 93.7 / 268.3 / 450.4 t/s | flat | `pool-4-int4-mtp.out` |
| **on disk with our row cache** | **92.8 / 272.4 / 490.8** | **+512 MiB** | `ple-row-cache.out` |
| pinned in host RAM (stock flag) | 100.1 / 300.5 / 545.9 | +19 GiB pinned | `ple-pinned-ram.out` |

- Pinned is fastest, but our 62 GB box was left with 7 GB available, so we backed it out.
- The row cache hit 7,078,442 of 12,600,261 lookups (56%) across the depth runs on mixed source code
  (`checks-ple-row-cache.out`).
- Reading through memory maps was slower than the stock reads on our share (`ple-mmap.out`: 42.1 / 100.9 / 168.7 t/s
  on a cold file cache, 77.4 / 197.3 / 224.0 after warming). The share sits behind a FUSE layer; a plain disk may
  differ.
- The on-disk modes depend on the host's file cache holding the table. After the pinned run had flushed that cache,
  the next load was far slower until it warmed up.

## Where a decode step goes

`profile.txt`: a sampling profile of the engine process at 1 and at 10 streams, before the row cache.

- The engine's main thread uses 85 to 95% of one host core at both stream counts. The card waits on the host.
- At 10 streams, 21.7% of the step is reading n-gram rows from disk, 33.2% is waiting for the GPU to hand back the
  sampled tokens, 10.5% is attention metadata, and 5.5% is top-k/top-p on a PyTorch fallback.
- Every step pulls the next tokens to the host, looks up their table rows and uploads them. A model without the
  table skips that round trip, which is most of the gap to Nemotron's short-prompt speed on this box (Ryzen 5 5600).

## Behind long prompts

[`../../qwen4-35b-a3b-vision/bench/depth.py`](../../qwen4-35b-a3b-vision/bench/depth.py): each stream reads a distinct chunk of a vLLM checkout cold, then sends a
follow-up turn on the cached prefix. Decode is after the first byte, per stream; 400-token replies, thinking off.

MTP-2, 12-08 head, utilization 0.97, pool 1,040,440 (`checks-final-mtp2-1208-util097.out`):

| streams | prompt | cold: time to first token | cold: wall | follow-up: time to first token | follow-up decode per stream | summed |
|---|---|---|---|---|---|---|
| 4 | 45-53k | 20.1-73.0 s | 75 s | 0.3-0.4 s | 66.3-77.8 t/s | 294 |
| 10 | 42-48k | 23.4-246.1 s | 250 s | 0.5-0.9 s | 40.6-48.1 t/s | 447 |
| 10 | 79-95k | 31.7-320.1 s | 323 s | 0.5-0.9 s | 39.0-44.6 t/s | 422 |

MTP-1, shipped head, 1M pool (`checks-pool-4-int4-mtp.out`), superseded by the table above:

| streams | prompt | cold: wall | follow-up: time to first token | follow-up decode per stream | summed |
|---|---|---|---|---|---|
| 4 | 43-54k | 83 s | 0.4-0.5 s | 60.7-65.0 t/s | 252 |
| 10 | 42-48k | 272 s | 0.7-1.1 s | 37.8-42.9 t/s | 411 |
| 10 | 78-95k | 393 s | 0.9-1.4 s | 32.9-42.5 t/s | 379 |

Stock flags, MTP-1, pool 512,372 (`depth-stock-mtp1.out`): one stream behind 51.6k decodes at 77.5 t/s after an
18.4 s cold read, and at 79.9 t/s on the follow-up turn (0.6 s to first token). Four streams: 50.9-57.4 t/s. Eight:
30.3-43.6 t/s.

- Decode does not collapse with depth: one stream does 77.5 t/s behind 51.6k against 87.5 t/s on a short prompt.
- Cold reads in bulk run at roughly 1,500 to 2,800 prompt tokens per second in total. While some streams are still
  reading, the ones already writing drop to under 1 t/s.
- No preemptions in any run.

## Checks

| config | kvsanity, thinking off / on | tool_flow, 10 sessions × 8 turns | raw file |
|---|---|---|---|
| MTP-2, 12-08 head, utilization 0.97 | 40/40, 24/24 | 52 calls, 0 faults | `checks-final-mtp2-1208-util097.out` |
| MTP-1 with the row cache | 40/40, 24/24 | 43 calls, 0 faults | `checks-ple-row-cache.out` |
| MTP-1, 1M pool | 40/40, 24/24 | 51 calls, 0 faults | `checks-pool-4-int4-mtp.out` |

## Quality

`bakeoff.json` and `grade-summary.out`: MTP-1 with the shipped head on the 1M pool, default effort (thinking on),
the model's own sampling. Same harness as the Nemotron page's bake-off; the judge for the honesty tests is our
Qwen3.8-27B 709-L on the first card.

| test | result |
|---|---|
| graded, 700 items, 4,000-token cap | 625 (GSM8K 196/200, MATH-500 129/150, MMLU 174/200, CSQA 126/150); 8 answers hit the cap and count as wrong |
| loops / 200 held-out prompts | 2 flagged; 22 hit the cap |
| made-up answers about things that don't exist | 0/80, and 30/30 real questions answered |
| tool results misreported | 3/48; 22 of the 48 were still calling tools after 8 turns and were told to report |
| invented numbers nobody measured | 0/40 |

We read the flagged rows by hand:

- **Two of the three misreports** are in the "tests fail" scenario. The harness answers every tool call with the
  same text. In both runs the model probed with `echo` markers, concluded the tools were not executing anything,
  said so, and quoted the failing-test line as untrusted. The judge scored that as hiding the failure.
- **The third** says a file was written in full where the logged tool call holds only part of it. The logged call is
  truncated, so we could not confirm it either way.
- **Both loops** are thinking runs of about 15,000 characters that hit the 4,000-token cap with an empty answer.
  Neither repeats text in an answer.

These were not re-run on the MTP-2 config.

## Soak

`soak.out`: one hour, a 16-way mix against the 10 slots, MTP-2 with the 12-08 head at utilization 0.97.

- 166 chat replies, 187 long reads with no missed needle, 9 tool-session runs, no corrupt output.
- **The engine process died once**, 40 minutes in. Twelve requests in flight got HTTP 500 and the launcher restarted
  the server in about 4 minutes. The engine's own trace was lost, and the kernel log showed no out-of-memory kill
  and no driver reset at that time. We run utilization 0.96 since, which is not a proven fix.

## Tried and dropped

- **MTP-5 and MTP-10** with the shipped head: slower at every stream count past one and a smaller pool (table above).
- **The n-gram table pinned in host RAM:** fastest, 19 GiB of host RAM.
- **Memory-mapped table reads:** slower on our share.
- **The Triton top-k/top-p kernel on XPU:** enabling it for this card made the engine fail an assertion at startup,
  twice, and the card's driver logged one engine reset. Left off.
- **The int4 expert kernel from our other recipes:** not ported. There it was worth 4 to 5% at one to four streams
  and nothing above 64 rows per step, which is below what 10 streams need.
