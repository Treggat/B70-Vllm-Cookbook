# Ears for Qwen 4: training an audio input on one or two B70s

[← recipe page](../README.md)

Qwen4-35B-A3B takes text, images and video. Its tokenizer already reserves three audio tokens and its chat encoder
already turns an `audio` content part into them, but no released checkpoint fills those slots. This page is how we
gave the model ears: a frozen audio encoder borrowed from Qwen3-Omni, a small projector we trained through the
frozen int4 Qwen 4 on two Arc Pro B70s in about two days, and a vLLM plug-in that serves the result on the same
card as the model, next to image input. The seat we run (`qwen4`) is this build.

**The weights are not published.** Part of the training mix is our own audio library, which we cannot
redistribute, so the adapter stays ours. Everything else is here: the code, the public data recipe, every number
and what we would do differently next time. On one B70, the public-data version of this run takes about five
days; on two, about two.

```
sound -> [Qwen3-Omni audio encoder, frozen] -> [projector, trained] -> <|audio_pad|> slots -> Qwen 4 (frozen) -> text
         0.6B, 32 layers, 1280-d, 128 mel bins   LayerNorm, 2048 -> 4096 -> 2048    ids 248070 / 248076 / 248071
         16 kHz, 13 tokens per second of audio   GELU, 16.8 M params, fp32
```

## Where this stands, and what comes next

**Now (2026-12-18).** The plumbing works end to end: an `input_audio` part in a chat request reaches the model
through vLLM, a video's soundtrack and a plain audio file both arrive as sound through our agent harness, two clips
in one prompt are both understood, and text-only requests are untouched. On held-out clips the model captions
sounds, transcribes read speech with about one word wrong in forty, names a speaker's emotion and describes a
synth loop with its tempo and key ([results](#results)). Heavy Deckard, a fine-tune of the same base, takes the
projector as-is for speech but loses part of the learned caption style ([below](#the-same-ears-on-heavy-deckard)).

**What it does badly.** It hears thinly. After an audio file it answers in one sentence, and when asked several
questions it answers the first one. An unprompted "what happens in this video" describes the picture and skips the
soundtrack. It does not quote lyrics or speech unless cornered, and its music labels are coarse ("synthpop",
"electronic music with a heavy beat"). The same model given a video's frames plus its soundtrack answers fully:
the frames carry the answer style, and after pure audio it falls back to caption length.

**Why.** Every training sample was one prompt and one short target: a Clotho caption (one of its five; trained on
all five at once it answered every question with five captions), an AudioCaps caption, a label, a templated
sentence. Nothing in the mix taught the model to answer a multi-part question, to time an event, or to write a
paragraph about a sound. It learned "audio tokens, one sentence, stop".

**The next round.** Same encoder, same projector shape, same code; a different target distribution:

- paragraph-length targets (80-250 words) as a real share of the mix, captions kept but no longer dominant;
- prompts with three to five numbered questions whose target answers every one, in order;
- timed events ("an explosion at 16 s", "a woman says 'Oh my God' at 0:08"); subtitle files with sound tags carry
  the timestamps for free;
- verbatim transcription as its own task, with speaker, tone and emotion as a second task on the same clips;
- music detail: genre and sub-genre, instruments in order of prominence, a tempo bucket, vocal type, structure
  (intro, drop, fade or hard cut);
- bare "describe this" prompts whose targets cover everything audible, so completeness does not depend on the user
  naming the sound;
- teacher descriptions (Qwen3-Omni's Captioner or Thinking model) in place of every caption that was derived from a
  file name, which were the shortest, weakest targets in the set;
- if feasible, a few thousand samples with frames and soundtrack together, so picture-then-sound is trained rather
  than asked for in a preamble.

Before any new adapter replaces the served one it has to pass a fixed exam: the held-out clips below plus a music
video, a plain spoken clip and a dialogue scene, scored on questions answered, words quoted correctly, events timed within
2 s and whether a paragraph was reached when asked for one. Until then the agent harness asks for a full account in
its audio preamble, which lifts verbosity a little; the detail has to come from training.

## The design

**Encoder.** Only Qwen3-Omni-30B-A3B has open weights among Qwen's audio models (the later Omni models are API
only). Its audio tower (`Qwen3OmniMoeAudioEncoder`, 0.6B parameters) was trained on speech and general sound and
ends in two projection layers to 2048 dimensions. We take it from the
[Captioner](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Captioner) checkpoint (`thinker.audio_tower.*`, one
shard of the 30B model), keep it frozen in bf16, and feed it 128-bin Whisper mel features at 16 kHz. It emits 13
tokens per second of audio.

**Projector.** LayerNorm, a 2048 → 4096 linear, GELU, a 4096 → 2048 linear: 16.8 M parameters in fp32, the only
thing that trains. Its output overwrites the embeddings of the `<|audio_pad|>` tokens.

**Qwen 4, frozen, in the quantized form we serve.** Training runs through the same int4 checkpoint as the seat
(`ears/q4model.py`): the routed experts stay int4 and are unpacked per layer inside the forward pass, the 19 GiB
fp8 n-gram table stays on disk and is read through memory maps, everything else is bf16. No quantization library
is involved (the AutoRound kernel needs AVX-512, which our CPU lacks), and the model is never duplicated in bf16
(that would be 70 GB). Gradient checkpointing is on, with one twist: recomputing a MoE layer in bf16 can change
which experts a token routes to, so the router records its top-k in the forward pass and replays it in the
recompute. Linear attention uses the Triton kernels of
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention), which transformers picks up on XPU by
itself; without them the reference PyTorch path is about twenty times slower.

**Rendering a sample.** Qwen 4's own chat encoder renders a user turn of one audio part and a text prompt, then an
assistant turn with the target, thinking off. The single `<|audio_pad|>` it emits is expanded to one per encoder
token. Loss is on the target tokens and the end-of-turn token only. The n-gram table needs the raw token ids with
the placeholders in them (`ple_input_ids`), the same as vLLM does for images.

**Two cards.** `torchrun --nproc_per_node 2`: each process holds a full Qwen 4, the encoder and the projector on
its own card, reads its own share of the shards, and the projector gradients (67 MB) are averaged over gloo on the
CPU each step. Nothing is split across cards, which is what makes one card enough.

## One card or two

Each card holds the whole thing at 26.3-26.6 GiB (the log's `mem`), with a budget of 2,600 padded tokens per
step per card. One card therefore runs the same script with `NPROC=1`; it sees half the clips per step, so match
the data with twice the steps.

| | clips per second | 20,000 steps of 2,600 tokens per card | the data we trained on |
|---|---|---|---|
| two B70s (measured, the run below) | 1.85-2.5 | 51 h wall, restarts included | 20,000 steps |
| one B70 (measured at the smoke test, 0.5-0.7 clips/s against 1.6-1.8 on two) | about 0.7 | about 60 h | 40,000 steps, about 5 days |

The one-card figure is from a short smoke run on Clotho, not a full run; read it as the order of magnitude.
Doubling the token budget instead of the steps does not fit: 2,600 tokens already use 26.5 GiB of the 32.

## Data

Everything is cut to at most 30 s, 16 kHz mono FLAC, and packed into WebDataset tar shards of about 1 GB
(`ears/pack_shards.py`), one folder per source with a `train/` and an `eval/` split, so the spinning disks that hold
1.9 TB of downloads stream sequentially. Each sample is `<key>.flac` plus `<key>.json` with the source, a task, a
prompt, the target and the duration. The prompt is one of a few phrasings per task, picked by a hash of the id, so
a rerun writes identical shards.

The public sets, with what became the target. `ears/make_download_lists.py` writes a download list per set (URL,
path, size) and `ears/download.sh` fetches them resumably; together they were 1.86 TB.

| source | task | target | clips packed | hours |
|---|---|---|---|---|
| [Clotho](https://huggingface.co/datasets/CLAPv2/Clotho) | caption | one of the five captions, chosen at random per sample | 5,929 | 25 |
| [AudioCaps](https://huggingface.co/datasets/OpenSound/AudioCaps) | caption | the caption | 51,812 | 140 |
| [WavCaps](https://huggingface.co/datasets/cvssp/WavCaps) | caption | the caption; AudioCaps test clips dropped via the shipped blacklist; FreeSound every 3rd, AudioSet every 2nd | 80,264 | 402 |
| [Clotho-AQA](https://zenodo.org/records/6473207) | question | the majority answer; the question is the prompt | 11,939 | 75 |
| [FSD50K](https://zenodo.org/records/4060432) | label | the three most specific labels | 51,197 | 108 |
| [VGGSound](https://huggingface.co/datasets/Loie/VGGSound) | label | the class label; every 2nd train clip | 62,990 | 175 |
| [NSynth](https://magenta.tensorflow.org/datasets/nsynth) | music | a templated sentence from the file name (family, source, note, loudness); every 4th train note | 79,566 | 88 |
| [LibriSpeech](https://huggingface.co/datasets/openslr/librispeech_asr) | transcribe | the transcript, lower case | 292,367 | 982 |
| [Common Voice 17 en](https://huggingface.co/datasets/fsicoli/common_voice_17_0) | transcribe | the sentence | about 1,150,000 | |
| [People's Speech](https://huggingface.co/datasets/MLCommons/peoples_speech), clean subset | transcribe | the transcript; every 8th train file | 196,349 | 755 |
| [RAVDESS](https://zenodo.org/records/1188976) | voice | a templated sentence from the file name: who speaks, the line, the emotion | 2,452 | |
| [Song Describer](https://zenodo.org/records/10072001) | music | a caption; dropped at step 10,000 (its loss was not moving) | 1,106 | |

Plus about 370 hours of our own audio (our own recordings and our music and sample libraries) with targets from
tags, names and Whisper transcripts. It is not redistributable and does not appear in the published files; a
public-data run leaves it out.

The mix weights say how often a source is drawn, not how big it is, or speech would drown out everything else.
The final public part of ours: `clotho=1,audiocaps=3,librispeech=2,common-voice=2,ravdess=0.5,clotho-aqa=1,
nsynth=0.5,fsd50k=2,peoples-speech=1.5,vggsound=1.5,wavcaps=2`. Sources were added as their packing finished, by
restarting the run from its last checkpoint with a longer mix; `results/2026-12-18/ears/train-log-excerpt.txt` has
every restart.

Licenses differ: RAVDESS is CC BY-NC-SA, the BBC part of WavCaps is for research only, Common Voice needs you to
accept its terms on Hugging Face, and several sets are built on YouTube clips. Read each one before you train on
it, and say what you trained on if you publish.

## The run

Hyper-parameters, all in `ears/run_mixed.sh`: 20,000 steps, AdamW (betas 0.9 and 0.95, weight decay 0.01),
learning rate 1e-3 with 300 warm-up steps and a cosine decay to zero, gradient clipping at 1.0, 2,600 padded
tokens per step per card, samples longer than 1,024 tokens dropped, eval on 24 held-out batches every 500 steps.

It started from a projector that had seen 500 steps of Clotho alone (`ears/run_clotho_check.sh` is that run; its
eval was best at step 500 and worse at 750, overfitting 4.9k clips). The mixed run then went from 2026-12-15 8:05 PM
to 2026-12-17 11:00 PM on two cards, 1.85-2.5 clips per second, 26.3-26.6 GiB per card, a dozen restarts to add
sources as they were packed. Train loss 2.42 at step 1,000, 0.64 at step 20,000; eval loss 0.89 at the end.

**Which checkpoint.** The eval inside `train.py` draws the next 24 batches of an endless stream each time, so no two
evals see the same clips, and it weights by token, so long transcripts dominate it: its headline swung between
0.83 and 1.22 over the last 5,000 steps. `ears/compare_ckpts.py` scores candidates on identical clips with a fixed
seed, gives every source the same weight, and can also average checkpoints. On 150 batches per card
(`results/2026-12-18/ears/compare-ckpts.json`):

| candidate | macro loss, all 17 sources | macro loss, the 11 public sources |
|---|---|---|
| step 20,000 (final) | 1.024 | 1.082 |
| average of the last 4 checkpoints | 1.026 | 1.083 |
| average of the last 8 | 1.033 | 1.090 |
| step 15,500 | 1.063 | 1.113 |

The final checkpoint was best on 10 of 17 sources and within noise on the rest, so the swings were clip noise, the
model improved to the end, and with a cosine schedule ending at zero, averaging gave nothing. Per public source at
step 20,000: LibriSpeech 0.10, RAVDESS 0.19, NSynth 0.32, People's Speech 0.44, Clotho-AQA 0.50, Common Voice
0.57, FSD50K 1.09, VGGSound 1.42, WavCaps 2.20, AudioCaps 2.28, Clotho 2.78. Captions are the hardest targets:
there are many right captions for one sound.

## Results

Held-out clips from the eval splits (`ears/make_exam.py` pulls them with their reference text;
`results/2026-12-18/ears/references-public.json`). Our two own clips are left out of the published files.

**Before and after, offline** (`ears/listen.py`, the model in PyTorch on one card;
`results/2026-12-18/ears/listen-*.txt`):

| clip | reference | no projector | step 500, Clotho only | step 20,000 |
|---|---|---|---|---|
| Clotho, running water, 15 s | "Water is running loudly and then it trails off..." | "I'm not able to perceive or analyze audio" | water flowing, five ways | "Water is flowing down a stream with a constant rate." |
| Clotho, footsteps in leaves, 24 s | "A person is walking through leaves and occasionally stepping on a small branch..." | "your message may have been garbled" | footsteps, five ways | "A person is walking through a pile of leaves and twigs." |
| Clotho, rake through leaves and gravel, 18 s | "The rake is pulled through a pile of leaves, twigs and gravel..." | "I'm not able to perceive or describe audio" | scissors | "A person is shuffling pieces of paper around in a room." |
| AudioCaps, 10 s | "Constant rattling noise and sharp vibrations" | refusal | | "A sewing machine is running" |
| AudioCaps, 7 s | "A rocket flies by followed by a loud explosion and fire crackling as a truck engine runs idle" | refusal | | "A car is driving on a wet road." (wrong) |
| LibriSpeech, 14 s | "the english forwarded to the french baskets of flowers..." (43 words) | refusal | | the full sentence, one word wrong ("floated" for "forwarded") |
| RAVDESS, 4 s | "A man says 'Kids are talking by the door.' The voice sounds very calm." | refusal | | "A man says 'Kids are talking by the door.' The voice sounds calm." |

Step 15,500 gave "A woman is speaking" for a 30 s dialogue scene that step 20,000 transcribed in full, and
"neutral" where the final says "calm"; both make the same LibriSpeech slip and the same AudioCaps miss.

**Served** (`bench/ears_exam.py` against the seat, vLLM main, one B70, image and audio input on, 2026-12-18;
`results/2026-12-18/ears/exam-served.txt`): the same answers as offline, nearly word for word, in 0.4-1.0 s on the
first pass and 0.2-0.7 s warm, with 81-337 prompt tokens for clips of 4 to 24 s. A text-only question is unaffected
(0.2 s). Two clips in one prompt, "transcribe each one on its own line", come back as two transcripts.

Loading the seat takes about 110 s for the model plus about 60 s of engine start-up, 50 s more than without the
plug-in.

## Serving it

`serve/vllm_qwen4_ears/` is a vLLM plug-in, not a patch: the vLLM tree is untouched. It defines
`Qwen4EarsForConditionalGeneration`, the stock XPU `Qwen4ExpForConditionalGeneration` plus vLLM's own
`Qwen3OmniMoeAudioEncoder` and the projector, and a processor that turns an `input_audio` or `audio_url` part into
mel features with the same Whisper feature extractor as training and expands the one placeholder into 13 per
second. The chat renderer already writes `<|audio_start|><|audio_pad|><|audio_end|>` for an audio part, because
the tokenizer reserves them. At load time the model folder's tensors come first, then `audio_tower.*` and
`audio_projector.*` from the adapter folder.

1. Build the adapter folder once (CPU, about a minute): the encoder tensors in bf16 from the cached encoder, the
   projector in fp32 from a training checkpoint, a `config.json` and the feature extractor settings.

   ```sh
   /opt/b70/vllm-qwen4/venv/bin/python serve/build_adapter.py --ckpt /opt/b70/qwen4-ears/ckpt-mixed/ckpt-0020000.pt \
       --encoder /opt/b70/qwen4-ears/encoder --out /opt/b70/qwen4-ears/adapter
   ```

   `max_audio_seconds` in its config (default 120; we run 600) is both the profiling length and the request limit:
   600 s is 7,800 tokens per clip.

2. Copy `serve/qwen4-ears.extra.example` to `serve/qwen4-ears.extra` and start the launcher with the adapter:

   ```sh
   cp serve/qwen4-ears.extra.example serve/qwen4-ears.extra
   EARS_ADAPTER=/opt/b70/qwen4-ears/adapter EXTRA_FILE=$PWD/serve/qwen4-ears.extra \
     VENV=/opt/b70/vllm-qwen4 MODEL=/models/Qwen4-35B-A3B-W4A16-G128-FP8PLE sh serve/serve-qwen4-vision.sh 8000
   ```

   The launcher puts `serve/` on `PYTHONPATH` (vLLM inspects the model class in a subprocess, so `sys.path` alone
   fails) and exports `QWEN4_EARS_ADAPTER`.

3. Check it: `bench/ears_exam.py --clips <your exam folder>` sends each clip as `input_audio`, then a text-only
   question, then two clips in one prompt.

What the example flags change against the vision seat's:

| flag | why |
|---|---|
| `--model-class-overrides {"Qwen4MoeForConditionalGeneration":"vllm_qwen4_ears.model:Qwen4EarsForConditionalGeneration"}` | selects the plug-in class under the checkpoint's own architecture name, so every Qwen4-specific case in vLLM still applies |
| `--limit-mm-per-prompt {"image":16,"video":4,"audio":16}` | 16 clips per prompt; our harness turns older clips into text past that. Image and video stay on; a seat with both at 0 skips the vision tower |
| `--max-model-len 700000` | the audio encoder costs about 200k tokens of KV pool: 734,520 tokens with it, 936,175 without, so the 850k limit no longer fits |

Do not add `--language-model-only`: it raises on any multimodal embedding.

## The same ears on Heavy Deckard

[Heavy Deckard](../../qwen4-35b-a3b-heavy-deckard/README.md) is a fine-tune of the same base with the same
tokenizer, so we put the same adapter under it (its flags file has the two audio flags; the launcher takes the
same `EARS_ADAPTER`). Its KV pool is larger, so it kept the 850k limit. Speech transfers: the 30 s dialogue scene
comes back nearly identical, with different small slips. Part of the learned style does not: RAVDESS gives the
sentence but drops the emotion phrase, and a synth loop that Qwen 4 describes as "Synth pad loop, at 120 BPM, in
C# minor" becomes "A flute is playing a melody." A fine-tune moved the embedding space the projector was trained
into. The fix, if it matters, is a short extra pass (one to two thousand steps from the final checkpoint with
`--model` pointing at the Deckard folder); we have not run it.

## Train your own

From the [recipe's engine venv](RECIPE.md#the-engine) (vLLM main for XPU; torch 2.15.0+xpu, transformers 5.27
with `qwen4_moe` and `qwen3_omni_moe`), on a box with one or two B70s and a few TB of disk. Paths below are the
ones in the scripts; change them there or on the command line.

1. **Extra packages**, into the venv with `--no-deps` so torch stays pinned: `flash-linear-attention` and
   `fla-core` (0.6.1), `soundfile`, `soxr`, `webdataset`, `braceexpand`, `pyarrow`. `ffmpeg` on the path for mp4
   and odd FLACs.

2. **The encoder.** Download `Qwen/Qwen3-Omni-30B-A3B-Captioner` (only its audio tower is used, but it sits in a
   shard of the 30B model), then cache the tower on its own so every load takes two minutes instead of twenty:

   ```sh
   python ears/cache_encoder.py /data/models/Qwen3-Omni-30B-A3B-Captioner /opt/b70/qwen4-ears/encoder
   ```

3. **The gate**, before anything else: one forward and backward through all 40 layers of the int4 model on a card
   that is otherwise idle. It prints the projector's gradient norm and `GATE PASS`, and with `--ref-prompt` the
   next-token top-5 to compare with the served seat.

   ```sh
   ONEAPI_DEVICE_SELECTOR=level_zero:0 python ears/gate_backward.py --model /models/Qwen4-35B-A3B-W4A16-G128-FP8PLE --device xpu
   ```

   Ours: 22.1 GiB peak, 18.9 s forward and 29.5 s backward for 375 audio and 256 text tokens, top-1 " Paris" for
   "The capital of France is" (`results/2026-12-18/ears/gate-full-xpu.txt`). The first run compiles Triton kernels
   for about eight minutes. Run one probe at a time: two at once pushed a card past 32 GiB, the driver spilled to
   host RAM, and the box ran out of memory (the scripts now cap the allocator at 90% of the card).

4. **The data.** `python ears/make_download_lists.py --out /opt/b70/qwen4-ears/download-lists` writes one list per
   set; `LISTS=... DEST=/data/public bash ears/download.sh` fetches them (resumable; Zenodo ignores range requests,
   so its files restart from zero). Then pack each set; `_done` is the marker the trainer requires:

   ```sh
   python ears/pack_shards.py clotho --src /data/public/clotho --out /data/shards && touch /data/shards/clotho/_done
   ```

   `pack_shards.py --help` lists the sources it knows. Packing ran at 50-100 clips per second on 6 workers over a
   network share; the three big speech sets take the longest.

5. **A short check run** on Clotho alone (`ears/run_clotho_check.sh`, 1,500 steps on two cards; set `NPROC=1` for
   one). Eval loss should fall from about 2.5 to about 2.1 by step 500. Listen to a few held-out clips with
   `ears/listen.py --ckpt .../best-step500.pt clip.flac`; `--ckpt none` is the baseline without a projector.

6. **The mixed run**: `MIX=... bash ears/run_mixed.sh` (resumes from `latest.pt`, so adding a source is editing
   `MIX` and starting it again; `ears/restart_mix.sh` does that right after the next checkpoint). 20,000 steps on
   two cards or 40,000 on one.

7. **Pick the checkpoint** with `ears/compare_ckpts.py`, build the adapter and serve it ([above](#serving-it)).

## What broke

- **Reference kernels.** Without flash-linear-attention, transformers' gated delta rule and causal conv1d fall back
  to plain PyTorch: a 2-layer CPU smoke test took 380 s for the backward pass alone. With the Triton kernels on XPU
  the outputs agree to 0.5%.
- **A Python loop over experts** with three dequantizations each was 48 s per clip. One batched unpack per layer,
  experts bucketed by token count (routing is skewed: one expert took 1,450 of 2,596 tokens), brought it to
  1.9 s per clip at batch 4.
- **Checkpointing changes the routing.** transformers' gradient checkpointing recomputes a layer in bf16 and the
  router can pick different experts the second time (119 against 117 tokens for one expert). The router records
  its top-k and replays it; both passes must run identical ops. Checkpointing also works only in train mode.
- **WebDataset split the shards twice.** Its node and worker splitters are both off (the trainer hands each rank
  and worker its own shards), and `repeat=True` still ended after one pass, so the stream loops itself.
- **Five captions at once.** Clotho ships five captions per clip as one string; trained on it whole, the model
  answered every question with five captions. One caption per sample, chosen at random.
- **The trainer's eval is noisy** (above): pick checkpoints with `compare_ckpts.py`, not with the training log.
- **Serving:** `--language-model-only` raises on any multimodal embedding; the plug-in must be on `PYTHONPATH`, not
  only `sys.path`; Qwen3-VL's rotary position code raised "Unsupported modality: audio", so the plug-in gives audio
  tokens plain text positions and passes only image and video to it; the KV pool shrank by about 200k tokens, so
  `--max-model-len` had to come down to 700k; the MTP drafter warns that it drafts from text-only inputs for
  multimodal requests, which is fine.
- **Short targets, thin hearing** (the first section). The training code is not the limit; the targets are.

## Credits

- **[Alibaba Qwen](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Captioner)** for the Qwen3-Omni audio encoder
  (Apache-2.0), which does the hearing, and for reserving the audio tokens in Qwen 4.
- **[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)** (MIT) for the Triton kernels that
  made training through Qwen 4 practical on XPU.
- **[vLLM](https://github.com/vllm-project/vllm)** (Apache-2.0) for the Qwen3-Omni thinker code the plug-in reuses.
- The dataset authors listed in the data table; each set keeps its own license.
- **Claude** (Anthropic; Claude Fable 5.1, through Claude Code) wrote the training code, the plug-in and this
  page, and ran the training and the measurements.
