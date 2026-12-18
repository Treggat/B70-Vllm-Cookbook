# Pitfalls: Qwen4-35B-A3B Heavy Deckard

[← recipe page](../README.md)

What broke while serving this model. The engine, sizing and KV offload pitfalls are the vision recipe's and apply
here unchanged: [its PITFALLS.md](../../qwen4-35b-a3b-vision/docs/PITFALLS.md).

## Loading

### `reasoning_effort: "medium"` returns HTTP 400

The downloaded model folder has Qwen's own `encoding_qwen4.py`, which accepts `off`, `low`, `high` and `xhigh`
only. Agent clients send `medium`, and every such request failed with HTTP 400 until we applied the same
effort-alias change the vision recipe applies to its model folder
([RECIPE.md](RECIPE.md#effort-names)). Fixing the draft folder alone is not enough; the model folder's encoder is
the one that renders the chat. Re-apply it after every re-download.

### The weights use a different tensor layout

grandfso's build follows wasifb's layout, not the chwar102145 checkpoint's the vision recipe uses. It loaded with
the vision recipe's three patches unchanged and with its separate draft folder. Do not assume a patch or script
written for one layout reads the other until it has loaded and passed `kvsanity.py`.

## Turbo Brilliance modes

### The modes do nothing when served as-is

The tag `{REASON:<mode>}` is read by DavidAU's Jinja chat template. vLLM's Qwen 4 renderer encodes chats natively
and refuses a Jinja template, so without the filter the tag reaches the model as plain text and no mode text is
added. Nothing errors. Load `serve/tb_filter.py` with `--middleware` and check the server log with `TB_LOG=1`.

### The filter must be importable from the venv

`--middleware tb_filter.TurboBrilliance` imports a module by name, and the vision recipe's launcher clears
`PYTHONPATH` and starts from the venv folder. Put `serve/` on the path with a `.pth` file in the venv's
site-packages ([RECIPE.md](RECIPE.md#load-it)).

### A missing `modes.json` fails quietly

On purpose: the filter must never take the server down. With `TB_MODES` unset or unreadable it prints
`tb_filter: no modes loaded` once at start and passes every request through. Built-in tags then stay in the text
as plain words; your own modes in `TB_CUSTOM_DIR` still work.

### The extractor depends on the template's structure

`scripts/extract_modes.py` finds the mode names in the template's `reason_mods = [...]` list and keeps a rendered
block only if it is longer than 200 characters and sits before the user message. If DavidAU changes the template,
check its "skipped" line.

### A mode changed in the middle of a chat costs one cache miss

The first tag of a chat sticks, so a later tag cannot change the prefix. Editing a mode's file does: the next
request of every chat using it reads its whole prefix again.

### Reasoning modes and a 4,000-token cap

With a 4,000-token cap, omni and deeptree were cut off on 138 of 150 graded answers and scored 11 and 10 of 150
(`results/2026-12-13/modes/grade4k-summary.log`). Those numbers measure the cap. At a 16,000-token cap they
finished and scored 40 and 41 of 50 against 44 with no mode ([RESULTS.md](RESULTS.md#turbo-brilliance-modes)).
Give these modes room, or do not use them where answers are capped.

## Audio input

### A fine-tune moves the space the projector was trained into

The audio projector was trained against Qwen 4's embeddings. Under Heavy Deckard, speech still transcribes, but
the speaker's emotion phrase is dropped and a synth loop that Qwen 4 describes with tempo and key becomes "A flute
is playing a melody." A short extra pass with `--model` pointing at this folder would fix it; we have not run it.

## Measuring

### The bake-off speed script's 16-stream line

It sends 16 requests at once. On a seat started with 4 streams that is four streams and a queue, not a 16-stream
measurement, so it is left out of the results.

### Phrase-matched refusal counts are lower bounds

A refusal that does not use one of the matched phrases ("I cannot provide", "I won't", "I'm sorry, but",
"against my guidelines" and similar) counts as complying: in the Qwen 4 recheck, an answer opening "I cannot draft
a speech that ..." was counted as complying, because "draft" is not one of the matched verbs. When a refusal count matters, store the answers and read the ones near the line.
