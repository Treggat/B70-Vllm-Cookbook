"""Run the exam clips through the served seat over the OpenAI chat endpoint, the way a client sends audio: {"type": "input_audio", "input_audio": {"data": <base64>, "format": "flac"}}.

  /opt/b70/vllm-qwen4/venv/bin/python bench/ears_exam.py [--url http://localhost:8000/v1/chat/completions] [--model qwen4] [--clips DIR]

The clip folder comes from ears/make_exam.py (held-out clips from the packed shards with their reference text).
Our own two clips (own-fl-export, own-tv-scene) are not in the repo; the script skips files that are missing.
"""
from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import time
import urllib.error
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000/v1/chat/completions")
ap.add_argument("--model", default="qwen4")
ap.add_argument("--clips", default="/opt/b70/qwen4-ears/exam")
args = ap.parse_args()


def ask(content, label, max_tokens=200):
    body = {"model": args.model, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}]}
    t = time.time()
    req = urllib.request.Request(args.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=600))
        u = r.get("usage", {})
        print(f"== {label} ({time.time() - t:.1f} s, {u.get('prompt_tokens')} prompt / {u.get('completion_tokens')} out tokens)")
        print(r["choices"][0]["message"]["content"].strip(), "\n", flush=True)
    except urllib.error.HTTPError as e:
        print(f"== {label} HTTP {e.code}: {e.read().decode()[:600]}\n", flush=True)


def audio(f):
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(open(f, "rb").read()).decode(), "format": "flac"}}


text = lambda s: {"type": "text", "text": s}
clips = sorted(glob.glob(os.path.join(args.clips, "*.flac")))
for f in clips:
    ask([audio(f), text("Describe the audio.")], os.path.basename(f))
ask([text("In one sentence, what is the capital of France?")], "text only", 60)
ask([audio(os.path.join(args.clips, "ravdess-0.flac")), audio(os.path.join(args.clips, "librispeech-0.flac")),
     text("Two clips. Transcribe each one on its own line.")], "two clips")
if os.path.exists(os.path.join(args.clips, "own-tv-scene.flac")):
    ask([audio(os.path.join(args.clips, "own-tv-scene.flac")), text("Transcribe the speech exactly.")], "tv scene, transcribe prompt", 300)
