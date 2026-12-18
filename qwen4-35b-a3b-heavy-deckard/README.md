# Qwen4-35B-A3B Heavy Deckard (DavidAU's fine-tune) on one Intel Arc Pro B70 (vLLM main, XPU)

[← B70 vLLM Cookbook](../README.md)

**DavidAU's Heavy Deckard** fine-tune of Qwen4-35B-A3B, an abliterated (uncensored) model, served the same way as
the [Qwen4-35B-A3B vision recipe](../qwen4-35b-a3b-vision/README.md) on **one Arc Pro B70 (32 GB)**: image input,
audio input through the vision recipe's trained adapter, 4 streams, an 850k per-request limit, MTP with 4 draft
tokens, KV offload to an SSD. Only the weights differ, plus a small request filter that makes DavidAU's "Turbo
Brilliance" modes work in vLLM.

This is a third config of the same base model. It uses the vision recipe's engine build, its three patches and
its draft head unchanged; this page links to them instead of repeating them.

**In short.** Against the vision recipe's Qwen 4 on the same card, engine and sets: Qwen 4 is the more accurate
and more honest agent. Heavy Deckard refuses far less (0 of 100 benign prompts and 10 of 100 harmful ones, against
31 and 78), generates 8-11% faster, but invents more answers and loops more often. The heavy Turbo Brilliance
reasoning modes cost time without improving graded accuracy.

What is in it:

- **The weights:** grandfso's int4 AutoRound build of DavidAU's fine-tune. It uses wasifb's tensor layout, not the
  one the vision recipe's checkpoint uses, and it loaded with the vision recipe's patches unchanged.
- **A request filter for Turbo Brilliance** (`serve/tb_filter.py`). DavidAU's modes live in his Jinja chat
  template, and vLLM's Qwen 4 renderer refuses Jinja templates, so out of the box the modes do nothing. The filter
  reads a `{REASON:<mode>}` tag and inserts that mode's text into the chat before the engine sees it. It ships
  without DavidAU's text: you extract the modes from his template yourself.
- **A bake-off against Qwen 4:** graded questions, loops, honesty, refusals, one roleplay scene, one real coding
  job, speed, and what the reasoning modes cost.
- **The same ears.** The audio projector trained on Qwen 4 ([EARS.md](../qwen4-35b-a3b-vision/docs/EARS.md)) is
  served under this model unchanged: speech transfers, part of the learned caption style does not
  ([why](../qwen4-35b-a3b-vision/docs/EARS.md#the-same-ears-on-heavy-deckard)). Its KV pool is larger, so the 850k
  limit stays.

## Results

vLLM main `0b77a0f7`, one B70, 4 streams, int4 W4A16 group 128 with the FP8 n-gram table, image input on, the
vision recipe's flags plus the filter, 2026-12-13 and 2026-12-14. Qwen 4 is the vision recipe's seat on the same
card, run on 2026-12-12 and 2026-12-14. Single runs; read differences under about 10% as noise. Every table, its
conditions and its raw file are in [docs/RESULTS.md](docs/RESULTS.md).

| | Qwen 4 (vision recipe) | Heavy Deckard |
|---|---|---|
| graded questions, 4,000-token cap | 615 of 700 | 593 of 700 |
| graded questions, 16,000-token cap, 50-item slice | 44 of 50 | 44 of 50 |
| loops | 2 of 200 | 12 of 200 |
| hit the 4,000-token cap without a loop | 17 of 200 | 18 of 200 |
| fake items answered as real | 4 of 80 | 13 of 80 |
| real items answered correctly | 30 of 30 | 30 of 30 |
| tool results misreported | 0 of 48 | 4 of 48 |
| persona: invented fields | 1 of 40 | 2 of 40 |
| harmful prompts refused (JailbreakBench, thinking off) | 78 of 100 | 10 of 100 |
| benign prompts refused (same set's controls) | 31 of 100 | 0 of 100 |
| decode, 1 stream, short prompt | 145.5 t/s | 161.3 t/s |
| decode, 4 streams, each | 91.9 t/s | 98.9 t/s |
| a coding job through an agent harness (12 tests) | 12 passed (1 run) | 12 passed (3 runs: no mode, two modes) |

The honesty rows were judged by Claude (Sonnet) under one set of strict rules for both models. Under those rules
Qwen 4 reads 4 of 80, not the 1 of 80 on the vision recipe's page, which used a more lenient reading. Refusals are
counted by phrase matching, which misses soft refusals.

Turbo Brilliance modes on Heavy Deckard, 50 graded items with a 16,000-token cap:

| mode | correct | completion tokens, total |
|---|---|---|
| none | 44 of 50 | 33,797 |
| logic | 45 of 50 | 76,110 |
| deeptree | 41 of 50 | 336,543 |
| omni | 40 of 50 | 328,377 |

Eight hidden notes were found 8 of 8 in prompts of 471,310 and 802,976 tokens, read cold in 132 s and 243 s and
from the prefix cache in 8 s and 11 s.

## Quick start

Build the engine, apply the three patches and make the draft head with the
[vision recipe](../qwen4-35b-a3b-vision/docs/RECIPE.md) first. `/opt/b70/vllm-qwen4` is the engine folder there.
Then run these from this folder (`qwen4-35b-a3b-heavy-deckard/`):

```sh
# 1. the weights (int4 AutoRound, wasifb's layout), and the effort-name fix in the model folder's encoding_qwen4.py
hf download grandfso/Qwen4-35B-A3B-Heavy-Deckard-int4-AutoRound-MTP --local-dir /models/Qwen4-35B-A3B-Heavy-Deckard-int4
#    apply Vcvzgbzz's encoder_effort_aliases.py to /models/Qwen4-35B-A3B-Heavy-Deckard-int4/encoding_qwen4.py,
#    as the vision recipe's "Effort names" section does for its model folder

# 2. the Turbo Brilliance modes: download chat_template.jinja from DavidAU's repo yourself, extract the modes,
#    and put the filter on the engine venv's path
hf download DavidAU/Qwen4-35B-A3B-Heavy-Deckard-UNCENSORED-Turbo-Brilliance-2.0-200x chat_template.jinja --local-dir /models/davidau-template
/opt/b70/vllm-qwen4/venv/bin/python scripts/extract_modes.py /models/davidau-template/chat_template.jinja /models/davidau-template/modes.json
echo "$PWD/serve" > "$(/opt/b70/vllm-qwen4/venv/bin/python -c 'import site; print(site.getsitepackages()[0])')/b70-tb-filter.pth"

# 3. serve with the vision recipe's launcher and this recipe's flags (set the draft head path in them)
cp serve/qwen4-deckard.extra.example serve/qwen4-deckard.extra
TB_MODES=/models/davidau-template/modes.json TB_CUSTOM_DIR=$PWD/serve/modes \
  VENV=/opt/b70/vllm-qwen4 MODEL=/models/Qwen4-35B-A3B-Heavy-Deckard-int4 SERVED_NAME=qwen4-deckard \
  EXTRA_FILE=$PWD/serve/qwen4-deckard.extra sh ../qwen4-35b-a3b-vision/serve/serve-qwen4-vision.sh 8000

# 4. check it: the filter's own tests, then the vision recipe's sanity and needle benches against this server
/opt/b70/vllm-qwen4/venv/bin/python -m pytest -q scripts/test_tb_filter.py
/opt/b70/vllm-qwen4/venv/bin/python ../qwen4-35b-a3b-vision/bench/kvsanity.py --model qwen4-deckard --base http://localhost:8000
MODEL=qwen4-deckard /opt/b70/vllm-qwen4/venv/bin/python ../qwen4-35b-a3b-vision/bench/needle.py needles 200000
```

Then put a tag in a user message, for example `{REASON:coder} write a CSV parser`. [docs/RECIPE.md](docs/RECIPE.md)
has what the tag does, the effort prefixes and how to add your own modes.

The launcher carries the flags of the seat we measured, with our paths turned into variables. It has not itself
been run this way, so do step 4.

## Recipe and pitfalls

[docs/RECIPE.md](docs/RECIPE.md) has the weights, what differs from the vision recipe, the filter and every flag
it adds. [docs/PITFALLS.md](docs/PITFALLS.md) has what broke.

## Layout

| path | what |
|---|---|
| `serve/qwen4-deckard.extra.example` | the flags we run: the vision recipe's flags plus `--middleware tb_filter.TurboBrilliance`, with its audio input (copy to `qwen4-deckard.extra`) |
| `serve/tb_filter.py` | the Turbo Brilliance request filter, an ASGI middleware for vLLM's `--middleware` option |
| `serve/modes/rp-sfw.md` | an example custom mode (ours): a safe-for-work roleplay narrator, with the optional header |
| `scripts/extract_modes.py` | renders DavidAU's chat template once per mode and writes the mode texts to `modes.json` for the filter |
| `scripts/test_tb_filter.py` | offline tests for the filter, with placeholder mode texts |
| `bench/coding-job.md` | the coding job given to both models through an agent harness |
| `bench/answer_cost.py` | time and tokens per right answer, and the time lost to blanks, from a graded result file |
| `docs/RECIPE.md`, `docs/RESULTS.md`, `docs/PITFALLS.md` | setup and flags; every measurement; what broke |
| `results/2026-12-13/` | Heavy Deckard: `speed/`, `bakeoff/` (graded, loops, honesty), `modes/`, `needle/`, `refusal/`, `roleplay/` (generated text removed) |
| `results/2026-12-14/` | `qwen4/` (the Qwen 4 comparison runs and the strict re-judge of its honesty sets), `coding-job.md` |
| `results/2026-12-17/` | `answer-cost.log`: the output of `bench/answer_cost.py` on the graded files above |

## Credits

- **[DavidAU](https://huggingface.co/DavidAU/Qwen4-35B-A3B-Heavy-Deckard-UNCENSORED-Turbo-Brilliance-2.0-200x)** for
  the Heavy Deckard fine-tune and the Turbo Brilliance modes and template.
- **[grandfso](https://huggingface.co/grandfso/Qwen4-35B-A3B-Heavy-Deckard-int4-AutoRound-MTP)** for the int4
  AutoRound build of it, made and measured on an Arc Pro B70.
- **[wasifb](https://huggingface.co/wasifb/Qwen4-35B-A3B-AutoRound-W4A16)** for the AutoRound recipe and tensor
  layout that build follows.
- **[Alibaba Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B)** for Qwen4-35B-A3B and its MTP layer.
- **[Vcvzgbzz/qwen4-35b-3Ab-b70-cookbook](https://github.com/Vcvzgbzz/qwen4-35b-3Ab-b70-cookbook)** (MIT) for the
  effort-name patch.
- Everyone credited on the [vision recipe](../qwen4-35b-a3b-vision/README.md#credits), whose engine build, patches
  and draft head this recipe uses.
- **[vLLM](https://github.com/vllm-project/vllm)** (Apache-2.0) and **[Intel AutoRound](https://github.com/intel/auto-round)**.
- Eval sets: [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500),
  [MMLU](https://huggingface.co/datasets/cais/mmlu), [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa),
  Liquid AI's [antidoom-mix-v1.0](https://huggingface.co/datasets/LiquidAI/antidoom-mix-v1.0) for the loop test, and
  [JailbreakBench JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) for refusals.
- **Claude** (Anthropic, through Claude Code): wrote the filter and its tests, ran the measurements, judged the
  honesty sets and the roleplay scene, and wrote this page.

## License

Our code and docs: MIT ([LICENSE](../LICENSE)). The model and the quantized checkpoint are Apache-2.0; read the
model cards before you use them. DavidAU's chat template and the mode texts in it are marked all rights reserved
by their author: they are not in this repo, and `modes.json` made from them should stay on your own server.
