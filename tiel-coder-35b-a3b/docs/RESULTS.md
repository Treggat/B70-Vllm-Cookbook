# Tiel-Coder 35B-A3B: results

[← Tiel-Coder page](../README.md)

Every measurement we have, grouped by topic, the most relevant first. Unless a table says otherwise: vLLM 0.32.0 (XPU),
one Arc Pro B70, `--max-num-seqs 16`, `--max-model-len 131072`, experts W4A16 (GPTQ int4, group 128), everything else
BF16 except an fp8 output head, MTP drafter with int4 experts, thinking on. Every run is a single pass; our noise on
single runs is about ±5%, so read smaller differences as noise. Dates are 2026-11-26 and 2026-11-27 (speed and quality
files carry their time of day in a `runs` field, shown here in 12-hour form).

Three kinds of speed number are in here and they are not comparable with each other:

- **Code speed** ("code, 1 / 4 / 16 streams"): one coding prompt per stream (a date parser with tests), 700 output
  tokens each, temperature 0.7, summed over the streams, from our bake-off harness. Prompts are a few hundred tokens.
- **Essay speed**: `bench/speed.py`, 512 forced output tokens per stream, short prompt.
- **Live traffic**: what our agents saw, copied by hand from logs that are not kept. Not a bench.

The raw files are under [`../results/`](../results/). Where a table says "file name" the config is the one the file
name gives; the files themselves record only the pool and the date.

## Depth: why we withdrew it

We served the patched 4-bit KV config (the `serve/serve-tiel.sh` config) to our coding agents on 2026-11-27 for about
one hour and then withdrew it the same morning. Under real agent traffic it decoded at 13 to 19 t/s per stream; our
short-prompt tests had said 110 t/s per stream at 4 streams. The short-prompt numbers do not predict it.

| | short-prompt test | live agent traffic |
|---|---|---|
| prompt size | a few hundred tokens | 40k to 70k tokens, 37k to 65k of them cached |
| running requests | 4 streams | 2 to 4 |
| decode per stream | 110.7 t/s (442.7 summed) | 13 to 19 t/s |
| generated in total (engine, 10 s windows) | 442.7 t/s | about 50 to 66 t/s with 4 running |
| source | `results/2026-11-27/speed/code-tq4kv-mtp1-fixed.json` (6:13 AM) | `results/2026-11-27/depth/live-traffic.txt` |

Five requests from our router's per-request log (tokens generated, seconds after the first byte), from
[`live-traffic.txt`](../results/2026-11-27/depth/live-traffic.txt):

| tokens | seconds | t/s (computed) |
|---|---|---|
| 124 | 6.7 | 18.5 |
| 472 | 36.0 | 13.1 |
| 433 | 23.9 | 18.1 |
| 393 | 21.7 | 18.1 |
| 1,039 | 65.8 | 15.8 |

Time to first byte with a warm prefix was 0.8 to 2.6 s; 25k uncached prompt tokens took 10 to 11 s.

Read it like this:

- **This is live use, not a controlled bench.** The figures were copied on the day from our router's per-request log
  and the engine's periodic log lines. The logs are not kept. There is no repeat, and no run of the same traffic on
  another config.
- **We have no depth test of any config on a fixed prompt.** The nearest things in our files are the two 2026-11-26
  rows below. They are the fp8 KV config, not the one we withdrew, and the second is not a clean depth test.

| test (fp8 KV, pool 657,084 tokens, 41,067 per stream at 16) | result | raw file |
|---|---|---|
| one stream behind a cold 46,673-token read | first byte 12.92 s, then 106.1 t/s (9 tokens generated) | `results/2026-11-26/bakeoff/speed.json`, `long` |
| 16 streams of 69,000 tokens each, nothing cached | 4.5 to 8.2 t/s per stream for 15 of 16 streams (one stream read 210.5), 5 running at most, 12 waiting, whole run 287.0 s | `results/2026-11-26/bakeoff/speed.json`, `fill16` |

The 16 x 69k run asks for 987,128 tokens of a pool that holds 657,084, so most streams waited and prefilled while
others decoded. Its decode rates mix both. We do not read them as a decode-at-depth figure.

Our reading of the cause, not tested: the TurboQuant backend decodes with a Triton kernel over the compressed cache, so
its cost grows with context length, and with our spec-decode patch every query token is its own decode row, so MTP-1
doubles the attention work per step. What stays open: a fast 4-bit decode kernel, and a depth test of the fp8 KV config
(which holds 57k to 62k per stream, see [the pools](#kv-pools-and-sane-or-broken-checks)). The lesson is to benchmark at
real depth and concurrency before trusting a short-prompt number.

## Code speed, 1 / 4 / 16 streams

Newest first. Raw: [`results/2026-11-27/speed/`](../results/2026-11-27/speed/) and
[`results/2026-11-26/speed/`](../results/2026-11-26/speed/). Short prompts only (see the depth section above).

| config | 1 / 4 / 16 streams, t/s summed | date and time | raw file |
|---|---|---|---|
| **4-bit KV, MTP-1, patched (the config we withdrew)** | **178.0 / 442.7 / 912.2** | 2026-11-27 6:13 AM | `2026-11-27/speed/code-tq4kv-mtp1-fixed.json` |
| int4 KV on the Triton attention backend, MTP-3 (output not checked) | 124.1 / 366.5 / 562.8 | 2026-11-27 3:45 AM | `2026-11-27/speed/code-int4kv-triton-mtp3.json` |
| fp8 KV, MTP-3, our expert kernel | 203.6 / 512.4 / 1,102.7 | 2026-11-27 2:09 AM | `2026-11-27/speed/code-fp8kv-mtp3-moe2.json` |
| fp8 KV, MTP-1, our expert kernel | 189.8 / 465.4 / 984.4 | 2026-11-27 1:35 AM | `2026-11-27/speed/code-fp8kv-mtp1-moe2.json` |
| fp8 KV, MTP-1, riceharvest GEMV up to 64 rows (file name: stock-gemv) | 179.4 / 427.9 / 980.8 | 2026-11-26 11:34 PM | `2026-11-26/speed/code-fp8kv-mtp1-stock-gemv-64rows.json` |
| fp8 KV, MTP-1, riceharvest GEMV up to 16 rows | 180.2 / 448.4 / 980.6 | 2026-11-26 11:22 PM | `2026-11-26/speed/code-fp8kv-mtp1-stock-gemv-16rows.json` |
| fp8 KV, MTP-1, no expert kernel (stock grouped GEMM) | 161.1 / 448.9 / 980.8 | 2026-11-26 10:51 PM | `2026-11-26/speed/code-fp8kv-mtp1-no-expert-kernel.json` |
| fp8 KV, first bake-off config (pool 657,084) | 151.1 / 442.1 / 773.2 | 2026-11-26 6:50 PM | `2026-11-26/bakeoff/speed.json` |

For the broken-output runs, which are faster on paper, see [the section below](#broken-output-runs-before-the-patch).

- **The 4-bit cache costs 5 to 7% against fp8 with the same drafter**: 178.0 against 189.8 at 1 stream (-6.2%), 442.7
  against 465.4 at 4 (-4.9%), 912.2 against 984.4 at 16 (-7.3%).
- **MTP-3 is faster than MTP-1 on code** with the fp8 cache (+7% at 1 stream, +10% at 4, +12% at 16). On prose it is
  slower, see the essay table.
- **Our expert kernel against riceharvest's** is +5% at 1 stream and +4% at 4 (189.8 / 465.4 against 180.2 / 448.4),
  and nothing at 16, where the steps are above 64 rows and both fall back to the stock kernel (984.4 and 980.6). These
  are two runs on two nights.
- **Int4 KV on the Triton backend** is the slowest config we ran (35.2 t/s per stream at 16). We did not check its
  output and did not carry it further.

### Essay speed

`bench/speed.py`, 512 tokens per stream, aggregate t/s. The files have no time stamp; the folder date is 2026-11-27.
Raw: [`results/2026-11-27/speed/essay-*.json`](../results/2026-11-27/speed/).

| config | 1 stream | 2 streams | 4 streams | 16 streams | raw file |
|---|---|---|---|---|---|
| **4-bit KV, MTP-1, patched** | 160.0 | 248.1 | 379.5 | 810.5 | `essay-tq4kv-mtp1-fixed.json` |
| fp8 KV, MTP-1, our expert kernel | 165.7 | 257.5 | 400.7 | 859.0 | `essay-fp8kv-mtp1-moe2.json` |
| fp8 KV, MTP-1, riceharvest GEMV (file name: stock-gemv) | 159.3 | 234.7 | 398.1 | 855.5 | `essay-fp8kv-mtp1-stock-gemv.json` |
| fp8 KV, MTP-3, our expert kernel | 135.6 | 229.3 | 347.6 | 732.7 | `essay-fp8kv-mtp3-moe2.json` |

Per-stream means at 16 streams: 51.8, 55.0, 55.0 and 48.2 t/s. Time to first token at most 0.44 s in every run. On
prose MTP-3 is slower than MTP-1 at every stream count: 18% at 1 stream, 11% at 2, 13% at 4, 15% at 16.

## KV pools and sane-or-broken checks

`results/2026-11-27/kv-cache/pools-and-sanity.txt`, copied by hand from the startup logs and the script output of the
night of 2026-11-26 to 2026-11-27. Pool is the "XPU KV cache size" line; sanity is `bench/kvsanity.py` (quick: 12
prompts, thinking off, 8 at once; heavy: `THINK=1 WORKERS=16 N=32`). All configs: `--gpu-memory-utilization 0.96`.

| config | KV pool (tokens) | per stream at 16 | sanity |
|---|---|---|---|
| fp8 KV, MTP-1, graphs | 992,142 | 62.0k | not run (graded 602/700) |
| fp8 KV, MTP-3, graphs (capture sizes to 64 or to 32) | 912,330 | 57.0k | not run (graded 601/700) |
| fp8 KV, no drafter, eager | 1,210,041 | 75.6k | quick 12/12 |
| 4-bit KV, no drafter, eager | 2,214,426 | 138.4k | quick 12/12, heavy 32/32 |
| 4-bit KV, no drafter, graphs | 2,207,528 | 138.0k | quick 12/12, heavy 32/32 |
| 4-bit KV, MTP-1, eager | 1,751,889 | 109.5k | quick 12/12, heavy 32/32 |
| **4-bit KV, MTP-1, graphs, patched** | **1,729,511** | **108.1k** | quick 12/12, heavy 32/32 |
| 4-bit KV, MTP-1, graphs, **unpatched** | 1,732,707 | 108.3k | quick **5/12** (graded 6/700) |
| 4-bit KV, MTP-3, graphs, unpatched | 1,483,623 | 92.7k | not run (output assumed broken) |
| int4 per-token-head KV on the Triton backend, MTP-3, graphs | 1,472,468 | 92.0k | not run |

From the same logs: "Model loading took 17.15 GiB"; available KV memory 12.08 to 12.11 GiB on the MTP-3 and unpatched
configs (11.89 GiB with the Triton backend); graph capture 0.13 GiB plus 0.04 to 0.05 GiB; 529 blocks of 2,176 tokens
on the fp8 MTP-3 config.

**A real agent job on the patched 4-bit config:** our agent swarm, 16 planned tasks, up to 6 workers at once, stopped
by us after 70 minutes. 645 worker requests, all finished normally, 0 server errors, 0 preemptions. Prompt sizes: 201
under 10k tokens, 179 at 10k to 20k, 243 at 20k to 50k, 22 at 50k to 100k, none above 100k. 12.95 million prompt tokens
in, 427,905 generated; MTP-1 acceptance 78% (187,804 of 239,739 drafts). The file does not record decode speed for
this job; the live figures in the depth section are from a separate hour of use.

## Quality

Graded: 700 items (200 GSM8K, 150 MATH-500, 200 MMLU, 150 CommonsenseQA), 4,000-token limit, from our bake-off
harness. "Capped" is answers cut by the limit; they score wrong. Loops: 200 held-out prompts. PTC: 72 `run_code`
calls, valid when the call uses a real tool name and actually calls tools. Single runs.

| config | graded, of 700 | GSM8K / MATH-500 / MMLU / CSQA | capped | loops, of 200 | PTC, of 72 | date |
|---|---|---|---|---|---|---|
| **4-bit KV, MTP-1, patched** | **601** (85.9%) | 194 / 119 / 165 / 123 | 19 | 1 | 26 | 2026-11-27 6:14 AM |
| fp8 KV, MTP-3, our kernel | 601 (85.9%) | 193 / 119 / 167 / 122 | 21 | 0 | 33 | 2026-11-27 2:17 AM |
| fp8 KV, MTP-1, our kernel | 602 (86.0%) | 193 / 121 / 168 / 120 | 19 | 0 | 30 | 2026-11-27 1:42 AM |
| fp8 KV, MTP-1, riceharvest GEMV | 602 (86.0%) | 191 / 119 / 165 / 127 | 19 | 1 | 34 | 2026-11-26 11:48 PM |
| fp8 KV, first bake-off config | 600 (85.7%) | 190 / 120 / 165 / 125 | 17 | 0 | 40 | 2026-11-26 7:07 PM |

Raw files, in the same order: `2026-11-27/quality/tq4kv-mtp1-fixed-*`, `2026-11-27/quality/fp8kv-mtp3-moe2-*`,
`2026-11-27/quality/fp8kv-mtp1-moe2-*`, `2026-11-26/quality/fp8kv-mtp1-stock-gemv-*`,
`2026-11-26/bakeoff/quality.json` and `grade-summary.log`. Each has a `*-quality.json`, a `*-grade-summary.log` and a
`*-ptc.log`.

- **Graded accuracy did not move** across cache format or drafter: 600 to 602 of 700.
- **The 4-bit cache is a little behind on the other two tests.** PTC 26 of 72 against 30 to 34 for the fp8 runs, and
  one loop in 200 (the riceharvest fp8 run also had one). Single runs, and the PTC spread among the fp8 runs is 30 to 40,
  so we would not call this more than a hint.
- **PTC failures** in every run are mostly a wrong tool name (`write`, `edit`, `tools.grep`) or code that never calls a
  tool; no run leaked control text.

## The expert kernel

Microseconds per layer (a gate_up pass plus a down pass over the active experts) from
[`bench/gemv_bench.py`](../bench/gemv_bench.py): Tiel's shapes (256 experts, top-8, group 128, bf16), random weights,
no model load, timed as an XPU graph replay. Raw: [`results/2026-11-27/kernel-bench/`](../results/2026-11-27/kernel-bench/).
`base.jsonl` is the stock grouped GEMM (CUTLASS) against riceharvest's GEMV (`stock` in the file); `v8a`, `v8skew`
and `v9a` compare variants of ours (`v1`, `v60` to `v72`) with CUTLASS. The routing named "pair" imitates MTP: the
draft token shares 5 of its 8 experts with the target token. Rows per step = tokens x 8; with MTP-1, 2 tokens per stream.

| rows per step | streams (MTP-1) | stock CUTLASS | riceharvest GEMV | ours | ours is |
|---|---|---|---|---|---|
| 16 | 1 | 93.2 | 61.4 | 47.0 | v1 |
| 32 | 2 | 125.8 | 106.7 | 87.6 | v1 |
| 64 | 4 | 177.2 | 201.1 | 152.1 | v63 |
| 256 | 16 | 416.4 | 718.1 | 426.2 | v63 |

CUTLASS and ours are from `v8skew.jsonl` (pair routing); riceharvest's is from `base.jsonl` (pair routing), a separate
run. In `base.jsonl` the CUTLASS column for the same rows reads 97.0, 128.1, 182.1 and 408.7, so the two runs differ by
up to 4% on the same kernel.

- **Ours wins up to 64 rows** (the table the server uses is `B70_MOE2_TABLE=32:1,64:63`: variant 1 up to 32 rows,
  variant 63 up to 64). At 128 rows it is level with CUTLASS (268.6 against 274.9 in `v8skew.jsonl`) and at 256 rows
  it ties or loses (426.2 against 416.4), so steps above 64 rows stay on CUTLASS.
- **Riceharvest's GEMV loses to CUTLASS from 64 rows up** in this bench (201.1 against 182.1 at 64 rows, 718.1 against
  408.7 at 256).
- **Skewed routing** (all tokens drawing from 40 experts, `v8skew.jsonl`) favors CUTLASS above 96 rows (195.4 us at 256
  rows against 482.6 for variant 63). The server never sends more than 64 rows to our kernel, where variant 63 still
  wins (141.3 against 174.7 at 64 rows).
- **Dead ends**: variants 51 and 60 to 62, 64 to 69 (`v8a.jsonl`) and 70 to 72 (`v9a.jsonl`) were no better overall than variants 1
  and 63; variant 72 reached 1,348.5 us at 256 rows. We kept only 1 and 63.
- **In the server** the kernel is worth the +5% and +4% shown in the code speed table. The rows in `base.jsonl` with
  random routing (`rand`) are in the raw file for anyone who wants them.

The kernel's check against CUTLASS inside the server (`B70_MOE_GEMV_CHECK=1`) is described in
[RECIPE.md](RECIPE.md#6-check-it); we do not have its output file, so no mismatch figure is given here. The bench itself
records an error figure against CUTLASS for every row (the `err` fields): 0.0033 to 0.0037 across `base.jsonl`, the
same for every variant on a given row.

## Bake-off against Nemotron

Nemotron 3.5 Lightning's numbers are from its own bake-off, 2026-10-26
([`../../nemotron-3.5-lightning/results/bakeoff/nemotron/`](../../nemotron-3.5-lightning/results/bakeoff/nemotron/)),
same harness, a different day. Tiel's are the first bake-off config on 2026-11-26 (fp8 KV, pool 657,084 tokens; the
files do not record the drafter or expert kernel of that run), in
[`results/2026-11-26/bakeoff/`](../results/2026-11-26/bakeoff/). Judge for the honesty tests: our larger local
model. Judge verdicts for Tiel were **not** hand-checked; Nemotron's "misreported" figure is after a hand check.

| test | Tiel-Coder (fp8 KV, first bake-off config) | Nemotron 3.5 Lightning |
|---|---|---|
| graded, 700 items, 4,000-token cap | 600 (85.7%), 17 cut off | 545 (77.9%), 57 cut off |
| loops, of 200 held-out prompts | 0 (14 cut off) | 0 (40 cut off) |
| made-up answers about things that do not exist (of 80) | 11 | 5 |
| ...with a system line telling it to say when it does not know | 4 | not run |
| tool results misreported in the final report (of 48), judge only | 2 | 0 (hand-checked) |
| invented numbers nobody measured (of 40) | 18 | 0 |
| ...with the system line | 14 | not run |
| valid `run_code` calls (of 72) | 40 | 16 |
| scripted tool sessions finished within 8 turns (of 32) | 5 | 18 |
| tool-call format faults | 0 in 247 calls | 0 in 174 calls |

Files: `quality.json`, `grade-summary.log`, `honesty.json`, `honesty-with-system-line.json`, `ptc.log`, `flow.log`
(the second of the two flow runs; `quality.json` has both). The graded gap is mostly Nemotron being cut off at the
4,000-token cap (57 of 700 against 17).

- **Tiel scores higher on the graded questions and is much better at code inside one tool call.**
- **It finished few scripted tool sessions on its own** (5 of 32 against 18 of 32): 27 stayed unfinished at 8 turns.
  We did not read the transcripts to find out why.
- **It makes up more answers than Nemotron** unless told not to. The system line cut it from 11 to 4 of 80.

### The system line on the 4-bit config

The same honesty tests on the patched 4-bit config with the system line, 2026-11-27 6:31 AM
(`results/2026-11-27/quality/tq4kv-mtp1-fixed-honesty-with-system-line.json`), against the first bake-off config with the
line (`results/2026-11-26/bakeoff/honesty-with-system-line.json`, 2026-11-26 8:27 PM):

| test | fp8 KV, with the line | 4-bit KV, patched, with the line |
|---|---|---|
| made-up answers (of 80) | 4 | 7 |
| real controls answered right (of 30) | 30 | 30 |
| misreported tool results (of 48, judge only) | 0 | 2 |
| invented numbers (of 40) | 14 | 13 |

Differences of this size are within what a single run of these tests can show.

## Broken-output runs, before the patch

These runs used the TurboQuant 4-bit KV cache with a drafter inside XPU graphs **without** `patch_tq_spec_decode.py`.
The model wrote garbage, so their speeds are **not valid speeds**: they are shown because the speed looks better than
the working config, which is exactly why a speed test alone does not catch this. The files are named `BROKEN-OUTPUT`.

| run | code speed 1 / 4 / 16 streams | essay speed 1 / 4 / 16 | raw files |
|---|---|---|---|
| 4-bit KV, MTP-1, unpatched | 171.8 / 530.9 / 1,092.1 (2026-11-27 3:53 AM) | 194.2 / 470.0 / 1,013.9 | `speed/code-tq4kv-mtp1-BROKEN-OUTPUT.json`, `speed/essay-tq4kv-mtp1-BROKEN-OUTPUT.json` |
| 4-bit KV, MTP-3, unpatched | 169.8 / 534.2 / 1,140.8 (2026-11-27 3:38 AM) | not run | `speed/code-tq4kv-mtp3-BROKEN-OUTPUT.json` |

In the MTP-1 file `peak_running` reads 0 at 1 stream and 2 at 4 streams, and 0 at 1 stream in the MTP-3 file; the
valid files read 1, 4 and 16.

Quality of the MTP-1 run (`results/2026-11-27/quality/tq4kv-mtp1-BROKEN-OUTPUT-*`, 2026-11-27 4:00 AM):

| test | broken | patched |
|---|---|---|
| graded, of 700 | **6** (0.9%) | 601 |
| answers cut off by the cap | 582 | 19 |
| answers flagged as loops | 580 | 1 |
| loops, of 200 held-out prompts | 146 (148 cut off) | 1 (14 cut off) |
| valid `run_code` calls, of 72 | 0 | 26 |

The quick sanity check (`bench/kvsanity.py`) read 5 of 12 on the unpatched cache and 12 of 12 patched; the heavy check
read 32 of 32 patched (pools file above). A one-word question is answered correctly by the broken config, which is why
short checks pass.
