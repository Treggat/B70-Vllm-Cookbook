# Recipe: Qwen4-35B-A3B Heavy Deckard, step by step

[← recipe page](../README.md)

How to serve DavidAU's Heavy Deckard fine-tune on one B70. Paths are relative to the recipe folder
(`qwen4-35b-a3b-heavy-deckard/`). The config is from 2026-12-13.

This recipe changes the weights and adds a request filter. Everything else comes from the
[Qwen4-35B-A3B vision recipe](../../qwen4-35b-a3b-vision/docs/RECIPE.md); do these parts of it first:

1. [The engine](../../qwen4-35b-a3b-vision/docs/RECIPE.md#the-engine): vLLM main `0b77a0f7` built for XPU in
   `/opt/b70/vllm-qwen4`.
2. [The patch](../../qwen4-35b-a3b-vision/docs/RECIPE.md#the-patch) and the two patches under
   [Set it up](../../qwen4-35b-a3b-vision/docs/RECIPE.md#set-it-up): `patch_qwen4_b70.py`,
   `patch_qwen4_drafttrim.py`, `patch_offload_tailscan.py`. They applied to this model unchanged.
3. [The draft layer](../../qwen4-35b-a3b-vision/docs/RECIPE.md#the-draft-layer): Qwen's 12-08 MTP head made int4,
   in `/models/qwen4-35b-a3b-mtp1208-w4a16-g128`. This recipe uses that same folder as its draft head.
4. [KV offload to a drive](../../qwen4-35b-a3b-vision/docs/RECIPE.md#kv-offload-to-a-drive-optional), if you want it.

## The model and the checkpoint

[DavidAU/Qwen4-35B-A3B-Heavy-Deckard-UNCENSORED-Turbo-Brilliance-2.0-200x](https://huggingface.co/DavidAU/Qwen4-35B-A3B-Heavy-Deckard-UNCENSORED-Turbo-Brilliance-2.0-200x)
is a fine-tune of Qwen4-35B-A3B, abliterated so it refuses far less. Same architecture, same vocabulary. Its
model card describes "Turbo Brilliance" modes selected with a `{REASON:<mode>}` tag; they live in its Jinja chat
template (next section).

We serve [grandfso/Qwen4-35B-A3B-Heavy-Deckard-int4-AutoRound-MTP](https://huggingface.co/grandfso/Qwen4-35B-A3B-Heavy-Deckard-int4-AutoRound-MTP):

- routed experts: AutoRound symmetric int4, group 128, `auto_round:auto_gptq` packing (W4A16)
- the n-gram table: FP8, Qwen's own (the fine-tune did not change it)
- the tensor layout and BF16 pins of [wasifb's Qwen4 AutoRound build](https://huggingface.co/wasifb/Qwen4-35B-A3B-AutoRound-W4A16),
  not of the chwar102145 checkpoint the vision recipe uses
- tokenizer and `encoding_qwen4.py`: Qwen's official files
- the chat template: not included (it is marked all rights reserved)

Download it from this recipe's folder:

```sh
hf download grandfso/Qwen4-35B-A3B-Heavy-Deckard-int4-AutoRound-MTP --local-dir /models/Qwen4-35B-A3B-Heavy-Deckard-int4
```

The build ships its own int4 MTP head. We did not use it: the example flags point at the vision recipe's draft
folder, so the draft head is the same on both seats.

The speed script read a KV pool of 1,192,741 tokens on this seat against 936,175 on the vision recipe's seat
(`results/2026-12-13/speed/speed.log`, `results/2026-12-14/qwen4/speed.log`). We did not check where the
difference comes from.

## Effort names

The model folder's `encoding_qwen4.py` is Qwen's, so it has the same gap as the vision recipe's checkpoint:
`reasoning_effort` `medium`, `minimal` and `max` get HTTP 400. Apply
[Vcvzgbzz's `encoder_effort_aliases.py`](https://github.com/Vcvzgbzz/qwen4-35b-3Ab-b70-cookbook/blob/3aae605882ca140616bfc7ff2a14d8c15ef7e8ad/patches/encoder_effort_aliases.py)
to `/models/Qwen4-35B-A3B-Heavy-Deckard-int4/encoding_qwen4.py`, as the vision recipe's
[Effort names](../../qwen4-35b-a3b-vision/docs/RECIPE.md#effort-names) section does for its own model folder. The
draft folder already has it if you followed that recipe. Re-apply it after re-downloading the weights.

## Turbo Brilliance modes

DavidAU's template puts a block of mode text before the user message when the message carries a
`{REASON:<mode>}` tag. vLLM's Qwen 4 renderer encodes chats natively and refuses a Jinja chat template, so served
as-is the tag is just text and no mode is applied. `serve/tb_filter.py` does the template's job on the request,
as an ASGI middleware loaded with vLLM's `--middleware` option.

What it does to `POST /v1/chat/completions`:

- **The first tag of the chat picks the mode, and it sticks.** A later, different tag is removed and ignored:
  switching would rewrite earlier turns and throw away the prefix cache.
- **The mode's text goes in as its own user message before every user message**, the same text each time, so
  the prefix cache still hits on the next turn. System, assistant and tool messages are left where they are.
- **Every tag is removed** from the user text. An unknown tag (`{REASON:nope}`) is left as it is.
- **Effort prefixes**, as on the model card: `x` sets `reasoning_effort` to `xhigh`, `0` to `low`, `i` to off
  (the API spells off as `none`). `{REASON:xcoder}` is the coder mode with xhigh effort. The plain tags
  `{REASON:xhigh}`, `high`, `low` and `off` set the effort only.
- **No tag, no change:** the request passes through byte for byte. `TB_DEFAULT_MODE` sets a mode for chats
  without a tag.
- **Any error lets the request through untouched**, including a missing or broken `modes.json`.

Mode names come from DavidAU's template (vader, coder, omni, deeptree, logic, socrates, agi-brainstorm-coder and
many more). See his model card for what each is meant to do.

### Get the mode texts

The template is marked all rights reserved, so neither it nor any text of its modes is in this repo. Download it
from DavidAU's repo and extract the modes once, from this recipe's folder with the engine venv's Python (it needs
`jinja2`, which vLLM already installs):

```sh
hf download DavidAU/Qwen4-35B-A3B-Heavy-Deckard-UNCENSORED-Turbo-Brilliance-2.0-200x chat_template.jinja --local-dir /models/davidau-template
/opt/b70/vllm-qwen4/venv/bin/python scripts/extract_modes.py /models/davidau-template/chat_template.jinja /models/davidau-template/modes.json
```

`extract_modes.py` renders `{REASON:<mode>} hi` through the template once per mode and keeps the block it emits
before the user message. It prints how many modes it wrote and which it skipped. Keep `modes.json` on your server.

### Your own modes

`TB_CUSTOM_DIR` names a folder of your own modes: one file per mode, `<id>.md` or `<id>.txt` (letters, digits,
`-` and `_`; the id is lower-cased). The filter re-reads the folder at most every 2 s when a file is added,
removed or edited, so a new mode needs no restart. A file with a built-in mode's name replaces that mode.

A file may start with a header between two `---` lines (`label`, `group`, `order`, `hidden`). The filter drops
it and sends only the text below it; the keys are there for a client that builds a mode picker.
`serve/modes/rp-sfw.md` is our example: a safe-for-work roleplay narrator, used as `{REASON:rp-sfw}`.

Editing a mode in the middle of a chat changes that chat's prefix: one cache miss, then it hits again.

### Load it

Put `serve/` on the engine venv's import path once. The vision recipe's launcher clears `PYTHONPATH`, so use a
`.pth` file. From this recipe's folder:

```sh
echo "$PWD/serve" > "$(/opt/b70/vllm-qwen4/venv/bin/python -c 'import site; print(site.getsitepackages()[0])')/b70-tb-filter.pth"
```

The example flags carry `--middleware tb_filter.TurboBrilliance`. The filter reads these variables:

| variable | what |
|---|---|
| `TB_MODES` | path of `modes.json`; unset or unreadable = no built-in modes, requests pass through |
| `TB_CUSTOM_DIR` | folder of your own modes (optional) |
| `TB_DEFAULT_MODE` | mode for chats without a tag (optional; unset = none) |
| `TB_LOG=1` | one stderr line per rewritten request |

Its tests use placeholder texts, so they run without DavidAU's template. From this recipe's folder:

```sh
/opt/b70/vllm-qwen4/venv/bin/python -m pytest -q scripts/test_tb_filter.py
```

## What differs from the vision recipe

| | [vision recipe](../../qwen4-35b-a3b-vision/README.md) | this recipe |
|---|---|---|
| weights | chwar102145's int4 AutoRound, Qwen4-35B-A3B | grandfso's int4 AutoRound of DavidAU's Heavy Deckard, wasifb's layout |
| flags | `serve/qwen4-ears.extra.example` | `serve/qwen4-deckard.extra.example`: the same flags plus `--middleware tb_filter.TurboBrilliance`, at the 850k limit |
| audio input | the trained adapter, `EARS_ADAPTER=...` ([EARS.md](../../qwen4-35b-a3b-vision/docs/EARS.md)) | the same adapter and variable, unchanged |
| launcher | `serve/serve-qwen4-vision.sh` | the same file, with `EXTRA_FILE` pointing at this recipe's flags |
| effort-name fix | in its model and draft folders | in this model folder too |
| KV pool, from the speed script | 936,175 tokens | 1,192,741 tokens |

Image input, 4 streams, MTP with 4 draft tokens and the trimmed draft vocabulary, float32 state, nvfp4 KV, prefix
caching and the KV offload are all the same. The per-request limit differs: the vision recipe's seat drops to 700k
with the audio encoder loaded, this one keeps 850k because its pool is larger. The vision recipe's
[flag table](../../qwen4-35b-a3b-vision/docs/RECIPE.md#set-it-up) gives the reason for each.

## Serve it

Copy `serve/qwen4-deckard.extra.example` to `serve/qwen4-deckard.extra`, set the draft head path in it, and start
the vision recipe's launcher from this recipe's folder:

```sh
TB_MODES=/models/davidau-template/modes.json TB_CUSTOM_DIR=$PWD/serve/modes \
  EARS_ADAPTER=/opt/b70/qwen4-ears/adapter \
  VENV=/opt/b70/vllm-qwen4 MODEL=/models/Qwen4-35B-A3B-Heavy-Deckard-int4 SERVED_NAME=qwen4-deckard \
  EXTRA_FILE=$PWD/serve/qwen4-deckard.extra sh ../qwen4-35b-a3b-vision/serve/serve-qwen4-vision.sh 8000
```

Without an adapter, leave `EARS_ADAPTER` out and delete `"audio":16` and `--model-class-overrides ...` from the
`.extra`.

The launcher keys its compile cache on the flags file, so this seat and the vision seat do not share a stale
cache. The flags are those of the seat we measured; this exact command has not itself been run, so check it.

## Check it

With the server up, from this recipe's folder with the engine venv's Python:

```sh
python ../qwen4-35b-a3b-vision/bench/kvsanity.py --model qwen4-deckard --base http://localhost:8000   # normal text or broken text
MODEL=qwen4-deckard python ../qwen4-35b-a3b-vision/bench/needle.py needles 200000 400000                    # 8 hidden notes at depth
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-deckard","reasoning_effort":"medium","messages":[{"role":"user","content":"{REASON:coder} hi"}]}'
```

The last one must not return HTTP 400 (the effort-name fix), and with `TB_LOG=1` the server log shows
`tb_filter: mode=coder`.
