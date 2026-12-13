"""Needle retrieval at depth + second-stream-during-big-session test for a served Qwen4-35B-A3B.
  python needle.py needles 200000 400000 675000     # 8 needles per prompt, graded
  python needle.py second 675000                     # big cached session + newcomers (60k, then 300k)
Sizes are target prompt tokens; the chars/token ratio is measured first with a small probe."""
import json, os, random, sys, threading, time, urllib.request

BASE, MODEL = os.environ.get("BASE", "http://localhost:8000"), os.environ.get("MODEL", "qwen4")
VAULTS = ["amber", "birch", "cobalt", "delta", "ember", "fjord", "garnet", "harbor"]


def filler(seed, nchars):
    r, out, n, i = random.Random(seed), [], 0, 0
    while n < nchars:
        i += 1
        s = f"Record {seed}-{i}: station {r.randrange(113)} reported {r.randrange(97)} units on day {r.randrange(31) + 1}.\n"
        out.append(s); n += len(s)
    return out


def call(prompt, max_tokens, tag=""):
    body = {"model": MODEL, "max_tokens": max_tokens, "temperature": 0.2, "stream": True,
            "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, ttft, text, usage, err = time.time(), None, [], {}, None
    try:
        for line in urllib.request.urlopen(req, timeout=3000):
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                if (delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")) and ttft is None:
                    ttft = time.time() - t0
                if delta.get("content"):
                    text.append(delta["content"])
    except Exception as e:
        err = repr(e)[:200]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    res = {"tag": tag, "prompt": usage.get("prompt_tokens"), "cached": cached, "out": usage.get("completion_tokens"),
           "ttft": round(ttft, 1) if ttft else None, "wall": round(time.time() - t0, 1), "err": err, "text": "".join(text)}
    return res


def show(r):
    print({k: v for k, v in r.items() if k != "text"}, flush=True)


def ratio():
    r = call("".join(filler(999, 40000)) + "\nReply with OK.", 1)
    return 40000 / r["prompt"]


def needle_prompt(seed, tokens, cpt):
    lines = filler(seed, int(tokens * cpt))
    r = random.Random(seed * 7)
    codes = {v: f"{r.randrange(100000, 999999)}" for v in VAULTS}
    for k, v in enumerate(VAULTS):
        pos = int(len(lines) * (0.04 + 0.92 * k / (len(VAULTS) - 1)))
        lines.insert(pos, f"SECURITY NOTE: the access code for vault {v} is {codes[v]}.\n")
    q = ("\nThe records above contain eight security notes, one for each vault: " + ", ".join(VAULTS) +
         ". Give the access code for every vault as a JSON object mapping vault name to code. Use only what the notes say.")
    return "".join(lines) + q, codes


def grade(r, codes):
    return [v for v in VAULTS if codes[v] not in r["text"]]


def needles(sizes, cpt):
    for t in sizes:
        p, codes = needle_prompt(t, t, cpt)
        r = call(p, 6000, f"needle {t}")
        miss = grade(r, codes)
        show(r); print(f"NEEDLES {t}: {8 - len(miss)}/8 missed={miss}", flush=True)


def second(big, cpt):
    p, codes = needle_prompt(big, big, cpt)
    show(call(p, 6000, "A warm (needle question)"))
    essay = p + "\nAfter the JSON, write a 2500-word report describing the records in detail."
    for name, btok in (("B 60k", 60000), ("B 300k", 300000)):
        res = {}
        ta = threading.Thread(target=lambda: res.update(a=call(essay, 3500, f"A long gen during {name}")))
        ta.start(); time.sleep(8)
        bp = "".join(filler(btok + 1, int(btok * cpt))) + "\nHow many records are listed above? Answer with the number and one sentence."
        b = call(bp, 400, name)
        ta.join()
        show(res["a"]); show(b); print(f"{name} answer: {b['text'][:160]!r}", flush=True)
    r = call(p, 6000, "A after newcomers (needle question)")
    miss = grade(r, codes)
    show(r); print(f"NEEDLES after: {8 - len(miss)}/8 missed={miss}", flush=True)


if __name__ == "__main__":
    cpt = ratio()
    print(f"chars/token {cpt:.2f}", flush=True)
    sizes = [int(x) for x in sys.argv[2:]]
    needles(sizes, cpt) if sys.argv[1] == "needles" else second(sizes[0], cpt)
