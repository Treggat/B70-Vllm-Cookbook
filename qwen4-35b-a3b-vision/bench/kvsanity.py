"""Sane-or-broken check for a served model. Not a quality score: it only tells normal text from degenerate text, which
is what a broken KV-cache format produces. 12 prompts (4 with a ~2.5k-token context so decode runs over cached
blocks), 300 tokens each, 8 at once. A reply FAILS if it compresses too well (loops), repeats one word 12+ times in a
row, or misses a known answer.
  python kvsanity.py --model qwen4 --base http://localhost:8000
env: THINK=1 (thinking on, 1,500 tokens)  WORKERS=16  N=32 (prompts are reused in rotation)
Exit code 0 = at least 83% pass."""
import argparse, json, re, sys, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor

FILLER = " ".join(f"Record {i}: station {i * 7 % 113} reported {i * 13 % 97} units on day {i % 31 + 1}." for i in range(1, 181))
PROMPTS = [
    ("What is 17 * 23? Show the multiplication steps, then give the result.", "391"),
    ("What is the capital of Australia? Answer in one sentence, then add two facts about the city.", "Canberra"),
    ("Write a Python function is_prime(n) with a short docstring and three assert tests.", "def is_prime"),
    ("Explain in one paragraph how a hash table handles collisions.", None),
    ("A train travels 60 km in 45 minutes. What is its speed in km/h? Explain briefly.", "80"),
    ("List the first ten prime numbers, comma separated, then say how many of them are even.", "29"),
    ("Write a haiku about rain, then explain its imagery in two sentences.", None),
    ("Translate to French: 'The library opens at nine in the morning.' Then explain one grammar point.", None),
    (FILLER + "\n\nIn the records above, what did Record 3 report, on which day? Quote the line.", "39 units"),
    (FILLER + "\n\nHow many records are listed above? Then describe the pattern of the data in two sentences.", "180"),
    (FILLER + "\n\nWrite a Python function that parses one of the record lines above into a dict.", "def "),
    (FILLER + "\n\nSummarize in three sentences what kind of data the records above contain.", None),
]


def ask(args, i):
    q, want = PROMPTS[i]
    body = {"model": args.model, "max_tokens": 1500 if THINK else 300, "temperature": 0.6, "top_p": 0.95,
            "chat_template_kwargs": {"enable_thinking": THINK}, "messages": [{"role": "user", "content": q}]}
    req = urllib.request.Request(args.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        d = json.load(urllib.request.urlopen(req, timeout=1800))
        m = d["choices"][0]["message"]; t = (m.get("content") or "") + (m.get("reasoning_content") or m.get("reasoning") or "")
    except Exception as e:
        return i, False, f"ERROR {e!r}"[:160]
    raw = t.encode("utf-8", "replace")
    ratio = len(zlib.compress(raw)) / max(len(raw), 1)
    rep = re.search(r"(\b\S+\b)(?:\W+\1\b){11,}", t) or re.search(r"(.)\1{40,}", t)
    ok = len(raw) > 30 and ratio > 0.22 and not rep and (want is None or want.lower() in t.lower())
    return i, ok, f"ratio {ratio:.2f} rep {bool(rep)} want {want!r}: " + t[:110].replace("\n", " ")


import os
THINK = os.environ.get("THINK") == "1"; WORKERS = int(os.environ.get("WORKERS", "8")); N = int(os.environ.get("N", "12"))
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen4"); ap.add_argument("--base", default="http://localhost:8000")
args = ap.parse_args()
ask(args, 1)  # triggers the load
with ThreadPoolExecutor(WORKERS) as ex:
    res = sorted(ex.map(lambda j: ask(args, j % len(PROMPTS)), range(N)))
good = sum(ok for _, ok, _ in res)
for i, ok, info in res:
    print(("PASS" if ok else "FAIL"), i, info)
print(f"SANITY {good}/{N} think={THINK} workers={WORKERS}")
sys.exit(0 if good >= N * 0.83 else 1)
