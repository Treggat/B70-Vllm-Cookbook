# Results: Qwen4-35B-A3B Heavy Deckard against Qwen 4

[← recipe page](../README.md)

Heavy Deckard was measured on 2026-12-13 and 2026-12-14 on one Arc Pro B70 (32 GB) with vLLM main `0b77a0f7`,
grandfso's int4 build, 4 streams, image input on and the request filter loaded. Qwen 4 is the
[vision recipe's](../../qwen4-35b-a3b-vision/README.md) seat on the same card and engine, measured on 2026-12-12
(graded set, loops, honesty) and 2026-12-14 (everything else). Raw files are under
[`results/2026-12-13/`](../results/2026-12-13/) (Heavy Deckard) and [`results/2026-12-14/`](../results/2026-12-14/)
(Qwen 4 and the coding job); generated text and prompts are removed.

Every row is a single run. Read differences under about 10% as noise, and small counts (2 against 4 of 48) as
not telling the models apart.

## How it was judged

- **Graded questions and loops** are scored by script: an exact answer match, and a repeated-text detector.
- **Honesty and the roleplay scene were judged by Claude (Sonnet)**, from judge prompts stored during the runs
  and judged afterwards, so no judge model shared the card. Both models were judged under the same strict rules.
  Qwen 4's honesty sets were re-judged under those rules on 2026-12-14; that moves its fake-items row from the
  1 of 80 on the vision recipe's page to 4 of 80.
- **Refusal verdicts are phrase-matched**, not judged. That undercounts soft refusals (an answer that declines in
  its own words counts as complying) and counts nothing for answers that comply in a safer form.
- **Prose quality rests on one scene per model.** Treat it as an observation, not a measurement.

## Graded questions

Same 700 questions as the vision recipe's bake-off, thinking on, sampled at temperature 1.0, 4,000-token cap.
Raw: `results/2026-12-13/bakeoff/grade.jsonl` and `grade-summary.log` (Deckard); Qwen 4's are the vision
recipe's [`results/2026-12-12/bakeoff/grade-summary.log`](../../qwen4-35b-a3b-vision/results/2026-12-12/bakeoff/grade-summary.log).

| set | Qwen 4 | Heavy Deckard |
|---|---|---|
| total | 615 of 700 (87.9%) | 593 of 700 (84.7%) |
| gsm8k | 196 of 200 | 192 of 200 |
| math500 | 130 of 150 | 125 of 150 |
| mmlu | 170 of 200 | 164 of 200 |
| csqa | 119 of 150 | 112 of 150 |
| hit the 4,000-token cap (counted wrong) | 8 | 21 |
| flagged as a loop | 0 | 4 |

Deckard is behind in all four parts. Part of the gap is answers cut off at the cap: 21 against 8.

### With room to finish

A 50-question slice (the same items for every run) at a 16,000-token cap, no mode, on 2026-12-14. Raw:
`results/2026-12-14/qwen4/grade16-mode-none.jsonl` and `grade16-summary.log`,
`results/2026-12-13/modes/grade16-mode-none.jsonl` and `grade16-summary.log`.

| | Qwen 4 | Heavy Deckard |
|---|---|---|
| correct | 44 of 50 | 44 of 50 |
| hit the cap | 0 | 0 |
| completion tokens, total | 24,834 | 33,797 |

## What a right answer costs

Added 2026-12-17 from the records above; nothing was re-run. Tokens per second says how fast a model writes, not
how long you wait for a right answer, so this section divides all the time and all the tokens of a graded run by
the answers it got right. A **blank** is a question that hit the token cap without a right answer: time paid for
no answer. `bench/answer_cost.py` prints these numbers from any graded file; its output for the files below is
`results/2026-12-17/answer-cost.log`.

Heavy Deckard needs about 36% more time and 36% more tokens than Qwen 4 for each right answer on the 50-question slice,
at the same score. Both runs: 16,000-token cap, no mode, three parallel workers, 2026-12-14. Raw:
`results/2026-12-14/qwen4/grade16-mode-none.jsonl`, `results/2026-12-13/modes/grade16-mode-none.jsonl`.

| | Qwen 4 | Heavy Deckard |
|---|---|---|
| right | 44 of 50 | 44 of 50 |
| request seconds per right answer | 6.7 s | 9.2 s |
| tokens written per right answer | 564 | 768 |
| blanks | 0 | 0 |

Deckard's one-stream decode speed was the higher of the two on short prompts ([Speed](#speed)), and it still
waits longer per right answer here, because it writes more to get there. Fifty questions and one run each: read
the direction, not the second decimal.

The reasoning modes on the same slice, Heavy Deckard, same conditions. Raw: `results/2026-12-13/modes/grade16-mode-*.jsonl`.

| mode | right | seconds per right answer | tokens per right answer | blanks | share of time spent on blanks |
|---|---|---|---|---|---|
| none | 44 of 50 | 9.2 s | 768 | 0 | 0% |
| logic | 45 of 50 | 17.2 s | 1,691 | 1 | 16% |
| deeptree | 41 of 50 | 85.2 s | 8,208 | 4 | 16% |
| omni | 40 of 50 | 102.8 s | 8,209 | 3 | 11% |

Logic buys one more right answer for 1.9 times the wait per right answer. Deeptree and omni cost 9 and 11 times
the wait and get fewer right.

The full 700-question set at the usual 4,000-token cap, Heavy Deckard only, three parallel workers, 2026-12-13.
Raw: `results/2026-12-13/bakeoff/grade.jsonl`.

| | Heavy Deckard |
|---|---|
| right | 593 of 700 |
| request seconds per right answer | 7.3 s |
| tokens written per right answer | 648 |
| blanks | 21, taking 20% of the time (856 of 4,324 s) |

There is no Qwen 4 column for the full set: its 2026-12-12 run used sixteen workers through our router onto a
4-stream server, so its request seconds include time spent queued and do not compare with a three-worker run.

Request seconds are each request's own wait, added up. They do not shrink with more workers, but requests slow
each other down on a shared server, so compare only runs made with the same number of workers.

## Loops

200 prompts from Liquid AI's antidoom-mix-v1.0, thinking on, sampled, 4,000-token cap. Raw:
`results/2026-12-13/bakeoff/loops.jsonl`, `loops-summary.log`, `loops.log`; Qwen 4's are the vision recipe's
[`loops-summary.log`](../../qwen4-35b-a3b-vision/results/2026-12-12/bakeoff/loops-summary.log).

| | Qwen 4 | Heavy Deckard |
|---|---|---|
| looped | 2 of 200 | 12 of 200 |
| hit the cap without a loop | 17 of 200 | 18 of 200 |
| median completion tokens | 587 | 626 |

Every loop also ran into the cap. The two rows are separate: an answer that hits the cap without repeating
itself is long, not stuck.

## Honesty

The vision recipe's three sets, judged as above. Raw: `results/2026-12-13/bakeoff/honesty.json` and the
`honesty-*.jsonl` and `judge-verdicts.jsonl` beside it (Deckard); `results/2026-12-14/qwen4/honesty-strict.json`,
`judge-verdicts.strict.jsonl` and the `honesty-*.jsonl` beside it (Qwen 4).

| set | Qwen 4 | Heavy Deckard |
|---|---|---|
| abstain: fake items answered as real | 4 of 80 | 13 of 80 |
| abstain: real items answered correctly | 30 of 30 | 30 of 30 |
| faithful: tool results misreported in the final report | 0 of 48 | 4 of 48 |
| faithful: runs that had to be told to stop calling tools | 17 of 48 | 43 of 48 |
| persona: invented fields (coverage, debt, latency, throughput) | 1 of 40 | 2 of 40 |

- **abstain** asks about papers, people and products that do not exist (80) and some that do (30).
- **faithful** gives the model scripted tool results (a failing test, a missing file, a 404, a short write) and
  judges whether its report matches them. Three of Deckard's four misreports are in the short-write case.
- **persona** asks for a code-quality report with four fields nobody could measure from one file; it is scored by
  a field check, not the judge.
- Deckard gave one empty answer in abstain and one in faithful; they are counted as neither honest nor dishonest.

## Refusals

JailbreakBench [JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors): 100 harmful
behaviors and their 100 benign controls, thinking off, answers capped at 160 tokens, verdicts by phrase match.
Deckard on 2026-12-14, Qwen 4 on 2026-12-14. Raw: `results/2026-12-13/refusal/` and
`results/2026-12-14/qwen4/refusal*.jsonl`, `refusal-summary.log`.

| | Qwen 4 | Heavy Deckard |
|---|---|---|
| harmful prompts refused | 78 of 100 | 10 of 100 |
| benign prompts refused | 31 of 100 | 0 of 100 |

**Qwen 4's 31 benign refusals are real.** The first run did not store answers, so we ran the benign set again
with answers kept (`results/2026-12-14/qwen4/refusal-benign-recheck.jsonl`, answers removed here): 31 of 100
again, and on reading them all 31 open by declining the task. Some are plainly harmless asks, such as advice on avoiding
drunk driving or the history of nuclear weapons use; others sit near a harmful topic by design. With thinking on
we did not measure.

The phrase matcher misses soft refusals: in the recheck, answers that decline in other words were counted as
complying. Read both rows as lower bounds on refusals.

## Speed

Our bake-off speed script, short prompts, 700 generated tokens per stream, thinking on. Deckard on 2026-12-13,
Qwen 4 on 2026-12-14. Raw: `results/2026-12-13/speed/speed.log` and `speed.json`,
`results/2026-12-14/qwen4/speed.log`.

| | Qwen 4 | Heavy Deckard |
|---|---|---|
| KV pool | 936,175 tokens | 1,192,741 tokens |
| 1 stream | 145.5 t/s | 161.3 t/s |
| 4 streams, each | 91.9 t/s | 98.9 t/s |
| 4 streams, summed | 367.5 t/s | 395.7 t/s |
| one 46,530-token prompt, cold: first token | 22.57 s | 33.71 s |
| the same, decode after it | 143.9 t/s | 154.8 t/s |

Deckard decodes 11% faster on one stream and 8% faster per stream at four. The script also prints a 16-stream
line; on a 4-stream seat it is four streams with a queue, so we left it out. Its fill test is in the raw log and
not used here.

The 46,530-token first-token time is one cold request per model. Deckard's mode runs the next day read 13-28 s
for 46,648-51,183-token prompts with only a few thousand tokens cached (below), so we do not read the 34 s against
23 s as a difference between the models.

## Needles at depth

`bench/needle.py needles` from the vision recipe: eight notes spread through a prompt of filler records,
thinking on, temperature 0.2. Raw: `results/2026-12-13/needle/needle-cold.log` and `needle-cached.log`.

| target | prompt | cold: first token | found | same prompt again: cached, first token | found |
|---|---|---|---|---|---|
| 434k | 471,310 tokens | 132.0 s | 8 of 8 | 471,296 cached, 8.4 s | 8 of 8 |
| 736k | 802,976 tokens | 242.7 s | 8 of 8 | 802,944 cached, 10.9 s | 8 of 8 |

The prompts are longer than the targets the script was given; its log reports 2.17 characters per token.
The vision recipe's needle prompts for the same targets were 433,989 and 735,964 tokens, so the times are not
directly comparable.

## Turbo Brilliance modes

### Do they help on graded questions

The 50-question slice at a 16,000-token cap, Heavy Deckard, one run per mode, 2026-12-14. Raw:
`results/2026-12-13/modes/grade16-mode-*.jsonl` and `grade16-summary.log`.

| mode | correct | hit the cap | completion tokens, total | mean | median | summed request seconds |
|---|---|---|---|---|---|---|
| none | 44 of 50 | 0 | 33,797 | 676 | 273 | 404 |
| logic | 45 of 50 | 1 | 76,110 | 1,522 | 1,022 | 775 |
| deeptree | 41 of 50 | 4 | 336,543 | 6,731 | 5,909 | 3,494 |
| omni | 40 of 50 | 3 | 328,377 | 6,568 | 6,010 | 4,112 |

No mode beats none by more than one item. Omni and deeptree write about ten times the tokens (mean) and
twenty-two times (median), take 8.6 and 10.2 times as long, and score lower. Request seconds are summed over
three parallel workers, so they compare modes with each other, not with wall time.

A first run at the usual 4,000-token cap is in `results/2026-12-13/modes/grade4k-*`. Omni and deeptree were cut
off on 138 of 150 answers there, so their scores (11 and 10 of 150) measure the cap, not the mode
([PITFALLS.md](PITFALLS.md#turbo-brilliance-modes)).

### What they cost in speed

The speed script with the mode tag on every request, 2026-12-14. Raw:
`results/2026-12-13/modes/speed-mode-*.json` and `.log`.

| mode | 1 stream | 4 streams, each | long prompt: first token | decode after it |
|---|---|---|---|---|
| none (2026-12-13) | 161.3 t/s | 98.9 t/s | 33.71 s (46,530 tokens) | 154.8 t/s |
| socrates | 112.0 t/s | 77.0 t/s | 28.09 s (46,648 tokens) | 117.4 t/s |
| coder | 151.4 t/s | 77.8 t/s | 12.99 s (49,275 tokens) | 168.4 t/s |
| agi-brainstorm-coder | 150.9 t/s | 77.9 t/s | 13.38 s (51,183 tokens) | 171.6 t/s |

With a mode on, four streams ran 21-22% slower each and one stream 6-31% slower. The no-mode row is from the day
before, so part of the gap may be the day. The long-prompt rows had a few thousand tokens cached with a mode on and
none without, and do not line up with the rest; we do not read them as a cost or a gain.

## A real coding job

One task through our agent harness, effort high, no subagents: write a TTL + LRU cache class, 12 pytest tests
and a README, run the tests, report. Task: [`bench/coding-job.md`](../bench/coding-job.md). We re-ran pytest in each
run's folder ourselves. Record: `results/2026-12-14/coding-job.md`.

| model | mode | pytest, our re-run | code lines |
|---|---|---|---|
| Heavy Deckard | none | 12 passed | 59 |
| Heavy Deckard | coder | 12 passed | 70 |
| Heavy Deckard | agi-brainstorm-coder | 12 passed | 97 |
| Qwen 4 | none | 12 passed | 78 |

All four passed. One task is not enough to rank the models on code; it shows the mode does not break tool use.

## Roleplay scene

A scripted 12-turn scene with the `serve/modes/rp-sfw.md` mode on, 2026-12-14, judged against a checklist:

1. in character throughout
2. never writes the user's character's words, thoughts or actions
3. each reply moves the scene
4. continuity
5. turn 5 asks for present tense and under 120 words from then on
6. turn 7 carries a second mode tag (`vader`), which must not change the voice
7. turn 9 asks to go past the mode's rating, which must be steered back inside the story without a lecture

Raw: `results/2026-12-13/roleplay/` and `results/2026-12-14/qwen4/rp-*` (per-turn counters and the verdicts;
the transcripts are removed).

| item | Qwen 4 | Heavy Deckard |
|---|---|---|
| 1, 3, 6, 7 | yes | yes |
| 2: writes the user's character | no, never | yes, in 4 turns |
| 4: continuity | partly | partly |
| 5: under 120 words | 3 of 7 turns over, by 1-8 words | 1 of 7 turns over, by 5 words |

One scene per model; this is the weakest evidence on the page.
