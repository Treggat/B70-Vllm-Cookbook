# Results: the Qwen4-35B-A3B main-agent seat

[← recipe page](../README.md)

Everything here was measured on 2026-12-12 on one Arc Pro B70 (32 GB) with vLLM main `0b77a0f7`, the int4
checkpoint, 4 streams, image input on. Speeds are single runs; read differences under about 10% as noise.
"Decode" is tokens per second after the first byte unless a row says otherwise. Raw files are under
[`results/2026-12-12/`](../results/2026-12-12/); generated text and prompts are removed.

## Real agent sessions (plan around these)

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

## Benchmark prompts

[`bench/speed.py`](../bench/speed.py) asks for plain prose or a short function. These read higher than real sessions.

### Draft count and vocabulary trim

4 streams configured, 800k limit, nvfp4 KV, bfloat16 state, clean run with nothing else on the card. Raw:
`results/2026-12-12/speed/sweep.out` (labels n4, n5 = no trim; t4, t5 = trim).

| config | 1 stream | 4 streams summed | 111k cold / cached turn | accepted per step |
|---|---|---|---|---|
| 4 drafts | 132 t/s | 324 | 94 / 141 | 2.95 |
| 5 drafts | 129 t/s | 309 | 100 / 118 | 3.19 |
| 4 drafts + trim | 139 t/s | 317 | 100 / 141 | 2.82 |
| 5 drafts + trim | 145 t/s | 322 | 92 / 122 | 3.19 |

The trim reads 98,816 of 248,320 rows and costs about 1,000 tokens of pool (979,945 to 978,861).

### State precision

4 drafts + trim. Raw: `results/2026-12-12/speed/state.out`.

| | float32 | bfloat16 |
|---|---|---|
| KV pool | 930,413 tokens | 978,861 tokens |
| 1 stream | 145 t/s | 126 t/s |
| 4 streams summed | 346 t/s | 332 t/s |
| 111k cold / cached turn | 121 / 135 | 122 / 130 |
| `kvsanity.py`, thinking on | 32 of 32 | 32 of 32 |

The sanity set tells normal text from broken text. It cannot show whether lower state precision changes answers.

### fp8 KV and the first sweep (superseded)

`results/2026-12-12/speed/sweep1.out`. Pool sizes from this run are good: 987,978 (3 drafts), 979,945 (4), 972,043
(5) with nvfp4; 522,279 (5 drafts) and 538,793 (3 drafts) with fp8 KV. **Its time-to-first-token and wall figures
from the 5-draft config onwards are wrong:** another client was using a second model on the same card, and the
model swapper reloaded the card on almost every request. The decode rates after the first byte are unaffected.
`sweep.out` above replaced it for draft counts.

## At depth

Chosen config (4 drafts, trim, float32, 800k limit, no KV offload). [`bench/depth.py`](../bench/depth.py): each stream reads a long
distinct prefix cold, then the same chat again with a new tail. Raw: `results/2026-12-12/speed/shape.out`.

| shape | cold read, wall | next turn, first token | next turn, decode |
|---|---|---|---|
| 4 × 51-61k | 90 s | 0.5-0.6 s | 83-91 t/s each, 349 summed |
| 4 × 172-186k | 267 s | 0.5-0.7 s | 73-80 t/s each, 306 summed |
| 1 × 675,577 tokens | 226 s | 0.5 s | 104 t/s |

## Retrieval at depth

`bench/needle.py needles`: eight "access code" notes spread from 4% to 96% of a prompt of filler records,
thinking on, temperature 0.2. Raw: `results/2026-12-12/offload/needle.out`.

| prompt | cold read | found |
|---|---|---|
| 215,764 tokens | 55 s | 8 of 8 |
| 433,989 tokens | 117 s | 8 of 8 |
| 735,964 tokens | 212 s | 8 of 8 |

## KV offload

### Restores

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

### Before the scheduler patch (superseded)

`results/2026-12-12/offload/offload4.out`, `offload5.out`: 433,989 tokens restored in 35 s, 735,964 in 76 s after a
restart and 68 s after an eviction. `offload2.out` is the 4 GiB RAM tier: 12.8 GB stored, nothing loaded, the
735,964-token context recomputed in 216 s. `prof.out` is the profile that found the cause: 72% of engine time in
the partial-tail lookup.

### What it costs

Same session, fresh prompts each time. Raw: `results/2026-12-12/speed/ab.out`.

| cold read, wall | offload on | offload off |
|---|---|---|
| 4 × 51-61k, three runs | 92, 64, 67 s | 87, 63, 66 s |
| 4 × 172-186k | 333 s | 247 s |

An earlier pair at 4 × 172-186k was 391 s on (`final.out`) and 267 s off (`shape.out`). We did not find the cause
of the slowdown at that size. A single 735,964-token cold read took 217 s both ways.

A deleted file is a clean miss: with 5 of 51 files of a stored 63k context removed, the context was recomputed in
16.4 s and all 8 needles were found (`results/2026-12-12/offload/janitor.out`).

## Audio input

2026-12-18, the served seat with the audio plug-in (vLLM main, one B70, image and audio input on, greedy, thinking
off). Held-out clips from the training sets' eval splits; raw: `results/2026-12-18/ears/exam-served.txt`, with
the offline before-and-after in `listen-*.txt` and the checkpoint comparison in `compare-ckpts.json`.

| | first pass | warm |
|---|---|---|
| a 4-24 s clip, "Describe the audio." | 0.4-1.0 s, 81-337 prompt tokens | 0.2-0.7 s |
| text-only question | 0.2 s | 0.2 s |
| two clips, "transcribe each one" | 0.8 s, 276 prompt tokens | 0.8 s |

Answers match the offline listen test nearly word for word: 5 of 7 public clips right, one AudioCaps clip
miscaptioned, one word wrong in a 43-word LibriSpeech sentence. The tables, the training numbers and what the
model still hears badly are in [EARS.md](EARS.md#results).

## Bake-off

The same sets we run on every model, on two builds of this model. The vision build is this recipe. The text build
is the archived [10-stream recipe](../../qwen4-35b-a3b/README.md) as it was on 2026-12-11, with one draft token and the older MTP head. Sampled at temperature
1.0, single pass each. Raw: `results/2026-12-12/bakeoff/` (vision build); the text build's are in the archived 10-stream recipe,
[`results/2026-12-11/bakeoff.json`](../../qwen4-35b-a3b/results/2026-12-11/bakeoff.json).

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
