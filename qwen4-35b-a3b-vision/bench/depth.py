"""At-depth test shaped like an agent turn. N streams each read a long, distinct chunk of source code (cold), then the
same chat is sent again with the reply and a new user message (cached prefix + new tail).
  CORPUS=/path/to/a/source/tree python depth.py <chars per prompt> <streams,...>     e.g. depth.py 340000 10
env: BASE_URL (default http://localhost:8000), MODEL (default qwen4), CORPUS (a folder of .py files; we used a vLLM
checkout). About 3.7 characters per token here: 190000 chars is 42-54k tokens, 340000 is 78-95k.
Reports time to first token and decode tok/s AFTER the first byte, per stream. Thinking off, 400-token replies."""
import json, os, sys, time, threading, urllib.request, glob
BASE=os.environ.get("BASE_URL","http://localhost:8000"); MODEL=os.environ.get("MODEL","qwen4"); CH=int(sys.argv[1]); NS=[int(x) for x in sys.argv[2].split(",")]; MAXT=400
corpus="".join(open(f,errors="ignore").read() for f in sorted(glob.glob(os.path.join(os.environ["CORPUS"],"**","*.py"),recursive=True))[:1500])
def call(msgs):
    body={"model":MODEL,"messages":msgs,"reasoning_effort":"none","max_tokens":MAXT,"temperature":0.7,"stream":True,"stream_options":{"include_usage":True}}
    req=urllib.request.Request(BASE+"/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    t0=time.time(); first=None; u={}; text=""
    for line in urllib.request.urlopen(req,timeout=3000):
        if not line.startswith(b"data: ") or b"[DONE]" in line: continue
        d=json.loads(line[6:])
        if d.get("choices"):
            c=d["choices"][0]["delta"].get("content") or ""
            if c and first is None: first=time.time()
            text+=c
        if d.get("usage"): u=d["usage"]
    end=time.time(); first=first or end
    return {"ttft":first-t0,"dec":(u.get("completion_tokens",0))/max(end-first,1e-6),"p":u.get("prompt_tokens"),"c":u.get("completion_tokens"),"cached":(u.get("prompt_tokens_details") or {}).get("cached_tokens"),"text":text}
def phase(name,n,msgs_list):
    out=[None]*n
    def run(i):
        try: out[i]=call(msgs_list[i])
        except Exception as e: out[i]={"err":repr(e)[:200]}
    th=[threading.Thread(target=run,args=(i,)) for i in range(n)]; t=time.time(); [x.start() for x in th]; [x.join() for x in th]; dt=time.time()-t
    ok=[o for o in out if "err" not in o]; errs=[o for o in out if "err" in o]
    if ok: print(f"{name} x{n}: prompt {min(o["p"] for o in ok)}-{max(o["p"] for o in ok)} tok, cached {ok[0]["cached"]}, ttft {min(o["ttft"] for o in ok):.1f}-{max(o["ttft"] for o in ok):.1f}s, decode after first byte {min(o["dec"] for o in ok):.1f}-{max(o["dec"] for o in ok):.1f} t/s per stream, summed {sum(o["dec"] for o in ok):.0f}, wall {dt:.0f}s, errors {len(errs)} {errs[:1]}",flush=True)
    else: print(name,n,"ALL FAILED",errs[:1],flush=True)
    return out
off=int(time.time())%50000
for n in NS:
    base=[[{"role":"user","content":f"Session {off}-{n}-{i}. Here is part of a codebase:\n\n"+corpus[off+i*CH:off+(i+1)*CH]+"\n\nName three functions defined above and say in one sentence what each does."}] for i in range(n)]
    a=phase("cold read",n,base)
    nxt=[base[i]+[{"role":"assistant","content":(a[i].get("text") or "ok")},{"role":"user","content":"Now write a short unit test for the first of those functions."}] for i in range(n)]
    phase("next turn (cached prefix + new tail)",n,nxt)
    off+=n*CH
