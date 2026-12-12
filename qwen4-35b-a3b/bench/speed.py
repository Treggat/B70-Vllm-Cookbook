"""Short-prompt decode speed at N concurrent streams (not the at-depth test: see depth.py).
  python speed.py 1,4,10 [max_tokens]
env: BASE_URL (default http://localhost:8000), MODEL (default qwen4). Thinking off, temperature 0.7.
Prints summed tok/s, per-stream decode after the first byte, and the slowest time to first token."""
import json, os, sys, time, threading, urllib.request
BASE=os.environ.get("BASE_URL","http://localhost:8000"); MODEL=os.environ.get("MODEL","qwen4"); NS=[int(x) for x in sys.argv[1].split(",")]; MAXT=int(sys.argv[2]) if len(sys.argv)>2 else 600
def one(i,out):
    body={"model":MODEL,"messages":[{"role":"user","content":f"Run {i}. Write a Python function that parses ISO 8601 dates without the datetime module, with unit tests."}],"reasoning_effort":"none","max_tokens":MAXT,"temperature":0.7,"stream":True,"stream_options":{"include_usage":True}}
    req=urllib.request.Request(BASE+"/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    t0=time.time(); first=None; toks=0
    for line in urllib.request.urlopen(req,timeout=900):
        if not line.startswith(b"data: ") or b"[DONE]" in line: continue
        d=json.loads(line[6:])
        if d.get("choices") and first is None and (d["choices"][0]["delta"].get("content")): first=time.time()
        if d.get("usage"): toks=d["usage"]["completion_tokens"]
    out[i]=(toks,first-t0 if first else None,time.time()-(first or t0))
for n in NS:
    out=[None]*n; th=[threading.Thread(target=one,args=(i,out)) for i in range(n)]; t=time.time()
    [x.start() for x in th]; [x.join() for x in th]; dt=time.time()-t
    per=[o[0]/o[2] for o in out]
    print(f"streams {n}: {sum(o[0] for o in out)} tok, wall {dt:.1f}s, summed {sum(o[0] for o in out)/dt:.1f} t/s, per-stream decode after first byte {min(per):.1f}-{max(per):.1f} t/s, ttft {max(o[1] for o in out):.2f}s",flush=True)
