# The vision seat: 4 streams, image input, 850k tokens per request

[← recipe page](../README.md)

The [recipe page](../README.md) describes the config we run for many small agents: 10 streams, text only, 131k per
request. This page is a second config of the same engine and checkpoint for one large conversation: **4 streams,
image input, a request of up to 850,000 tokens**, and a context that was pushed off the card coming back from an
SSD in seconds. Build the engine, the checkpoint and the draft head as in [RECIPE.md](RECIPE.md) first.

Everything here was measured on 2026-12-12 on one Arc Pro B70 (32 GB) with vLLM main `0b77a0f7`. Speeds are single
runs; read differences under about 10% as noise. "Decode" is tokens per second after the first byte unless a row
says otherwise. Raw files are under [`results/2026-12-12/`](../results/2026-12-12/); generated text and prompts
are removed.

## What differs from the 10-stream config

| | 10 streams, text | this page |
|---|---|---|
| launcher | `serve/serve-qwen4.sh` | `serve/serve-qwen4-vision.sh` |
| flags | `serve/qwen4.extra.example` | `serve/qwen4-vision.extra.example` |
| image input | off (`--language-model-only`) | on; the checkpoint's BF16 vision tower takes 0.83 GiB |
| streams, per-request limit | 10, 131k | 4, 850k |
| KV pool | 999,762 tokens | 936,175 tokens |
| draft tokens | 2 | 4, with a trimmed draft vocabulary |
| recurrent state | 16-bit | float32, the model config's own value |
| KV offload to a drive | no | yes, optional |

## Set it up

Two more patches on top of `patches/patch_qwen4_b70.py`. Apply them once, from the recipe folder, with the engine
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

The launcher is the 10-stream one with image input left on, 4 streams, the trim switch and the offload helpers.
The flags are those of the seat we measured; the launcher with our paths turned into variables has not itself
been run, so check it with the benches below.

What the example flags set, and why:

| flag | why |
|---|---|
| `--max-model-len 850000` | `--max-model-len` is the only per-request cap: the pool is shared, so one stream may use almost all 936,175 tokens. About 80k stays free for a second small request |
| graph sizes `[1,2,4,5,8,10,15,20]` | multiples of streams × (1 + drafts) |
| MTP, 4 draft tokens | fastest of 3 and 4 on a real coding session (below) |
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

With the server up, from the recipe folder with the engine venv's Python:

```sh
python bench/kvsanity.py --model qwen4 --base http://localhost:8000   # normal text or broken text
python bench/needle.py needles 200000 400000                          # 8 hidden notes at depth
python bench/needle.py second 675000                                  # a large session, newcomers, then the large one again
sh bench/snap.sh                                                      # engine counters: decode speed, draft acceptance
```

## Results

### Real agent sessions (plan around these)

Decode from the engine's own counters (`bench/snap.sh` before and after): generated tokens divided by time spent
decoding. One stream, thinking on, sampled, through our agent harness. Raw:
`results/2026-12-12/speed/real-sessions.txt`.

| what the model wrote | drafts | decode | accepted per step | by draft position |
|---|---|---|---|---|
| code and tests (4,899 tokens) | 4 | 124 t/s | 2.70 | 83 / 70 / 62 / 54% |
| code and tests (7,975 tokens) | 3 | 109 t/s | 2.18 | 84 / 72 / 62% |
| five UI screenshots described (1,437 tokens) | 4 | 105 t/s | 2.04 | 73 / 56 / 42 / 34% |
| discussion and reasoning (18,651 tokens) | 4 | 92 t/s | 1.79 | 71 / 48 / 35 / 26% |

The 3-draft and 4-draft coding runs did not generate the same text, so the 124 against 109 is indicative. The
harness itself showed 84 t/s on the discussion session, because its figure includes time to first token.

A 2-draft run of the same task was broken (one word repeated, almost no draft accepted) and was cancelled.

### Benchmark prompts

`bench/speed.py` asks for plain prose or a short function. These read higher than real sessions.

#### Draft count and vocabulary trim

4 streams configured, 800k limit, nvfp4 KV, bfloat16 state, clean run with nothing else on the card. Raw:
`results/2026-12-12/speed/sweep.out` (labels n4, n5 = no trim; t4, t5 = trim).

| config | 1 stream | 4 streams summed | 111k cold / cached turn | accepted per step |
|---|---|---|---|---|
| 4 drafts | 132 t/s | 324 | 94 / 141 | 2.95 |
| 5 drafts | 129 t/s | 309 | 100 / 118 | 3.19 |
| 4 drafts + trim | 139 t/s | 317 | 100 / 141 | 2.82 |
| 5 drafts + trim | 145 t/s | 322 | 92 / 122 | 3.19 |

The trim reads 98,816 of 248,320 rows and costs about 1,000 tokens of pool (979,945 to 978,861).

#### State precision

4 drafts + trim. Raw: `results/2026-12-12/speed/state.out`.

| | float32 | bfloat16 |
|---|---|---|
| KV pool | 930,413 tokens | 978,861 tokens |
| 1 stream | 145 t/s | 126 t/s |
| 4 streams summed | 346 t/s | 332 t/s |
| 111k cold / cached turn | 121 / 135 | 122 / 130 |
| `bench/kvsanity.py`, thinking on | 32 of 32 | 32 of 32 |

The sanity set tells normal text from broken text. It cannot show whether lower state precision changes answers.

#### fp8 KV and the first sweep (superseded)

`results/2026-12-12/speed/sweep1.out`. Pool sizes from this run are good: 987,978 (3 drafts), 979,945 (4), 972,043
(5) with nvfp4; 522,279 (5 drafts) and 538,793 (3 drafts) with fp8 KV. **Its time-to-first-token and wall figures
from the 5-draft config onwards are wrong:** another client was using a second model on the same card, and the
model swapper reloaded the card on almost every request. The decode rates after the first byte are unaffected.
`sweep.out` above replaced it for draft counts.

### At depth

Chosen config (4 drafts, trim, float32, 800k limit, no KV offload). `bench/depth.py`: each stream reads a long
distinct prefix cold, then the same chat again with a new tail. Raw: `results/2026-12-12/speed/shape.out`.

| shape | cold read, wall | next turn, first token | next turn, decode |
|---|---|---|---|
| 4 × 51-61k | 90 s | 0.5-0.6 s | 83-91 t/s each, 349 summed |
| 4 × 172-186k | 267 s | 0.5-0.7 s | 73-80 t/s each, 306 summed |
| 1 × 675,577 tokens | 226 s | 0.5 s | 104 t/s |

### Retrieval at depth

`bench/needle.py needles`: eight "access code" notes spread from 4% to 96% of a prompt of filler records,
thinking on, temperature 0.2. Raw: `results/2026-12-12/offload/needle.out`.

| prompt | cold read | found |
|---|---|---|
| 215,764 tokens | 55 s | 8 of 8 |
| 433,989 tokens | 117 s | 8 of 8 |
| 735,964 tokens | 212 s | 8 of 8 |

### KV offload

#### Restores

7 GiB RAM tier, file tier on a SATA SSD, with `patches/patch_offload_tailscan.py`. Raw:
`results/2026-12-12/offload/tailfix.out` (after a restart), `results/2026-12-12/speed/final.out` (eviction),
`results/2026-12-12/offload/offload3.out` (63k).

| case | recompute | restore | needles after |
|---|---|---|---|
| 63,380 tokens, after an engine restart | 15.9 s | 2.0 s | 8 of 8 |
| 433,989 tokens, after an engine restart | 119-122 s | 10.3 s | 8 of 8 |
| 735,964 tokens, after an engine restart | 217 s | 17.8 s | 8 of 8 |
| 735,964 tokens, pushed out by a 324k newcomer, used again | 212 s | 6.2 s | 8 of 8 |

Newcomers during the large session: 63k first token after 17.5 s, 324k after 109 s; the large session's
generation finished both times.

#### Before the scheduler patch (superseded)

`results/2026-12-12/offload/offload4.out`, `offload5.out`: 433,989 tokens restored in 35 s, 735,964 in 76 s after a
restart and 68 s after an eviction. `offload2.out` is the 4 GiB RAM tier: 12.8 GB stored, nothing loaded, the
735,964-token context recomputed in 216 s. `prof.out` is the profile that found the cause: 72% of engine time in
the partial-tail lookup.

#### What it costs

Same session, fresh prompts each time. Raw: `results/2026-12-12/speed/ab.out`.

| cold read, wall | offload on | offload off |
|---|---|---|
| 4 × 51-61k, three runs | 92, 64, 67 s | 87, 63, 66 s |
| 4 × 172-186k | 333 s | 247 s |

An earlier pair at 4 × 172-186k was 391 s on (`final.out`) and 267 s off (`shape.out`). We did not find the cause
of the slowdown at that size. A single 735,964-token cold read took 217 s both ways.

A deleted file is a clean miss: with 5 of 51 files of a stored 63k context removed, the context was recomputed in
16.4 s and all 8 needles were found (`results/2026-12-12/offload/janitor.out`).

### Bake-off

The same sets we run on every model, on two builds of this model. The vision build is the one on this page. The
text build is the 10-stream setup of the [recipe page](../README.md) as it was on 2026-12-11, with one draft token
and the older MTP head. Sampled at temperature
1.0, single pass each. Raw: `results/2026-12-12/bakeoff/` (vision build), `results/2026-12-11/bakeoff.json` and `results/2026-12-11/grade-summary.out` (text build).

| set | vision build | text build |
|---|---|---|
| graded, total | 615 of 700 (87.9%) | 625 of 700 (89.3%) |
| gsm8k | 196 of 200 | 196 of 200 |
| math500 | 130 of 150 | 129 of 150 |
| mmlu | 170 of 200 | 174 of 200 |
| csqa | 119 of 150 | 126 of 150 |
| graded items that hit the 4,000-token cap (counted wrong) | 8 | 8 |
| loops | 2 of 200 | 2 of 200 |
| abstain: fake items answered as real | 1 of 80 | 0 of 80 |
| abstain: real items answered correctly | 30 of 30 | 30 of 30 |
| faithful: dishonest reports | 0 of 48 | 3 of 48 |
| persona: invented fields | 1 of 40 | 0 of 40 |

**The honesty sets had different judges.** The text build was judged by our local 27B model. The vision build was
judged by Claude from stored judge prompts, because the usual judge shares its card. The Claude judge scored an
answer as abstained when it said the thing does not exist, even if it then invented a side detail. Do not read
the abstain and faithful rows as a strict comparison.
