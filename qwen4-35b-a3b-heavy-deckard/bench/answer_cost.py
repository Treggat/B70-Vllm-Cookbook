"""What a right answer costs: time and tokens per right answer, from graded result files.

Tokens per second says how fast a model writes. It does not say how long you wait for a right answer: a model
that writes twice as much, or that keeps checking until it hits the token cap, can lose to a slower one. This
script reads the per-question records the graded run already keeps and reports that wait.

Run it from the recipe folder with any Python 3 (standard library only):

  python bench/answer_cost.py results/2026-12-13/modes/grade16-mode-none.jsonl [more files]

Each input line is one question: {"finish": "stop" | "length", "completion_tokens": n, "secs": s, "correct": bool}.

  per right answer   all request seconds (and all tokens written, thinking included) / right answers
  right, wrong       where the time went
  blank              hit the token cap without a right answer: time paid for no answer

Seconds are each request's own wait, added up, so they do not shrink with more parallel workers. Requests still
slow each other down on a shared server, so compare only runs made with the same number of workers.
"""
from __future__ import annotations

import json
import sys


def cost(rows: list[dict]) -> dict:
    right = [r for r in rows if r["correct"]]
    blank = [r for r in rows if not r["correct"] and r["finish"] == "length"]
    wrong = [r for r in rows if not r["correct"] and r["finish"] != "length"]
    secs = lambda rs: sum(r["secs"] for r in rs)
    toks = lambda rs: sum(r["completion_tokens"] or 0 for r in rs)
    n = len(right)
    return {"items": len(rows), "right": n, "secs": secs(rows), "tokens": toks(rows),
            "secs_per_right": secs(rows) / n if n else None, "tokens_per_right": toks(rows) / n if n else None,
            "groups": {k: (len(g), secs(g)) for k, g in (("right", right), ("wrong", wrong), ("blank", blank))}}


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for path in sys.argv[1:]:
        with open(path, encoding="utf-8") as f:
            rows = [r for r in map(json.loads, filter(str.strip, f)) if "error" not in r]
        c = cost(rows)
        print(f"{path}: {c['right']} of {c['items']} right")
        if c["right"]:
            print(f"  per right answer: {c['secs_per_right']:.1f} s, {c['tokens_per_right']:,.0f} tokens")
        print(f"  total: {c['secs']:,.0f} request seconds, {c['tokens']:,} tokens")
        for k, (n, s) in c["groups"].items():
            share = 100 * s / c["secs"] if c["secs"] else 0
            print(f"  {k:5s}: {n:3d} items, {s:7,.0f} s ({share:.0f}% of the time)")


if __name__ == "__main__":
    main()
