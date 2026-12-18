# Pitfalls: the Qwen4-35B-A3B main-agent seat

[← recipe page](../README.md)

What broke while building this seat. The loading and engine pitfalls shared with the archived 10-stream recipe (the int4
backend and AVX-512, JSON in flags, effort names) are in
[its PITFALLS.md](../../qwen4-35b-a3b/docs/PITFALLS.md).

## Sizing and draft tokens

### One request can take the whole pool

`--max-model-len` is the only per-request cap; the KV pool is shared and handed out on demand. We serve 850,000 of
a 936,175-token pool so a second request of up to about 80k still fits beside a full one.

### Draft acceptance depends on what is written

On one config, draft tokens were accepted 2.70 per step on code and 1.56 to 1.79 on discussion: 124 against 84 to
92 t/s. A bench that asks for plain prose read 133 to 145 t/s. Measure a real session with `bench/snap.sh` before
choosing a draft count.

### Two draft tokens gave garbage on this config

With the vocabulary trim and graph sizes `[1,2,3,4,6,8,9,12]` at 4 streams, the first reply was one word repeated
and almost no draft was accepted. We did not find the cause; the 10-stream config runs two draft tokens without the
trim. Read a real answer after any change to the draft count.

### fp8 KV halves the pool for nothing

`--kv-cache-dtype fp8` loads, the pool drops from about 980,000 to 522,279-538,793 tokens, and decode stays in the
same band as nvfp4.

### A judge model on the same card swaps the candidate out

Our honesty sets call a second local model as the judge. With the judge and the candidate behind one model swapper
on one card, every judged item reloaded the card. Store the judge prompts during the run and judge them afterwards.

## Audio input

[EARS.md](EARS.md#what-broke) has the training-side list. On the serving side:

### `--language-model-only` and audio do not mix

It raises on any multimodal embedding. The vision seat never set it; a text-plus-audio seat must not either. Set
`"image": 0, "video": 0` in `--limit-mm-per-prompt` instead, which skips the vision tower.

### The plug-in must be on `PYTHONPATH`

vLLM resolves the class named in `--model-class-overrides` in a subprocess, so adding `serve/` to `sys.path` in
the launcher process does nothing. The launcher exports `PYTHONPATH` when `EARS_ADAPTER` is set.

### The encoder costs about 200k tokens of pool

With the audio tower loaded, the KV pool is 734,520 tokens instead of 936,175, and the 850k per-request limit no
longer fits: the engine refuses to start. The ears flags file sets 700k.

### Rotary positions for audio

Qwen3-VL's position code raised "Unsupported modality: audio" at the first audio request. The plug-in gives audio
tokens plain text positions, as in training, and passes only image and video features on.

## KV offload to a drive

### Disk-only offload needs an NVIDIA library

`FSOffloadingSpec` reads files through cuFile and refuses a non-CUDA platform. On an Intel card use
`TieringOffloadingSpec`: a RAM tier in `/dev/shm`, then a `"type":"fs"` tier.

### The RAM tier must be larger than the context

With `--kv-offloading-size 4`, a 735,964-token context (about 4.9 GB) was written to disk and never loaded: the
load counter stayed at zero and the context was recomputed in 216 s. With 7 it restores. The container's
`--shm-size` has to cover the tier.

### A killed engine leaves its RAM tier behind

The tier is a set of `vllm_offload_*.mmap` files in `/dev/shm`. After two loads in an 8 GiB `/dev/shm` the third
start fails with `Insufficient space in /dev/shm for CPU KV offload shared region`. Remove the files before a start
and when the engine exits; `serve/serve-qwen4-vision.sh` and `scripts/kv-shm-clean.sh` do both.

### The file tier never deletes

It writes about 7 KB per token, one 14.5 MB file per 2,176 tokens, on every prefill and not only on eviction.
Cap the folder yourself (`scripts/kv-janitor.sh`) and put it on a drive you can wear out. A deleted file is a clean
cache miss.

### Restores were slow until the scheduler was patched

While a restore is in flight, the scheduler rescans every 64-token boundary of the waiting prompt on every step:
72% of engine time in a profile. `patches/patch_offload_tailscan.py` stops at the first boundary that is already in
flight: 76 s to 18 s for a 735,964-token context. The drive was never the limit.

### What it costs

The engine process held about 19.5 GB of host RAM with a 7 GiB tier. Cold reads of four very large contexts at
once (4 × 172-186k) were about a third slower with offload on; four 51-61k reads were not. We did not find the
cause.
