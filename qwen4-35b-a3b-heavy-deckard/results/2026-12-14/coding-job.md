# Coding job through an agent harness, 2026-12-14

Task text: `bench/coding-job.md`. One chat per run, effort high, no subagents, the model picked in the chat; a mode
run puts the tag in front of the task text. Scored afterwards from the files on disk, by running
`python -m pytest -q` in each run's folder ourselves, not from the chat's own report.

This file is a hand record of that check. The runs' folders and the harness transcripts are not kept here.

| run | model | mode | pytest, our re-run | code lines |
|---|---|---|---|---|
| 1 | Heavy Deckard | none | 12 passed | 59 |
| 2 | Heavy Deckard | coder | 12 passed | 70 |
| 3 | Heavy Deckard | agi-brainstorm-coder | 12 passed | 97 |
| 4 | Qwen 4 (vision recipe) | none | 12 passed | 78 |
