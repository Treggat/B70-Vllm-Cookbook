"""Standalone bench: the stock CUTLASS int4 grouped GEMM against b70_moe::gemv (riceharvest) and b70_moe2::gemv (ours)
at Tiel-Coder's expert shapes on one B70. No model load. One "layer" = gate_up (K=2048, N=1024) + down (K=512, N=2048),
256 experts, top-8, group 128, bf16. LAYERS distinct weight sets rotate so the 24 MB L2 cache does not hold them.
Timed as an XPU graph replay (how the server runs decode), device time from events.
  python gemv_bench.py <out.jsonl>        (run with the serving venv's python, card pinned with ZE_AFFINITY_MASK)
env: TOKENS=1,2,4,8,16,32  ROUTING=rand,pair,skew,hot  IMPLS=cutlass,stock,v1,v63  LAYERS=8  REPS=20  SPLIT=1
     B70_MOE_GEMV_SO (riceharvest .so, for IMPLS=stock)  B70_MOE2_SO (ours, for v<N> = b70_moe2::gemv variant N)"""
import json, os, sys, time
import torch
import vllm_xpu_kernels._xpu_C  # noqa: F401  registers torch.ops._xpu_C
from vllm_xpu_kernels.fused_moe_interface import implement_zp

dev = torch.device("xpu")
E, TOPK, H, I, GS = 256, 8, 2048, 512, 128
SHAPES = {"up": (2 * I, H), "down": (H, I)}            # (N, K)
TOKENS = [int(x) for x in os.environ.get("TOKENS", "1,2,4,8,16,32").split(",")]
ROUTING = os.environ.get("ROUTING", "rand,pair").split(",")
IMPLS = os.environ.get("IMPLS", "cutlass,stock").split(",")
L = int(os.environ.get("LAYERS", "8")); REPS = int(os.environ.get("REPS", "20"))
if "stock" in IMPLS:
    torch.ops.load_library(os.environ["B70_MOE_GEMV_SO"])
if any(i.startswith("v") for i in IMPLS):
    torch.ops.load_library(os.environ["B70_MOE2_SO"])

g = torch.Generator().manual_seed(0)
W = []
for _ in range(L):
    lay = {}
    for name, (n, k) in SHAPES.items():
        q = torch.randint(0, 256, (E, n, k // 2), dtype=torch.uint8, generator=g).to(dev)
        b = torch.empty_like(q).to(torch.int8)
        for e in range(E):
            b[e] = implement_zp(q[e])
        s = (torch.rand(E, n, k // GS, generator=g) * 0.02 + 0.005).to(torch.bfloat16).to(dev)
        lay[name] = (b.contiguous(), s.contiguous())
    W.append(lay)
torch.xpu.synchronize()


def route(t, mode):
    ids = []
    for i in range(t):
        if mode == "pair" and i % 2 == 1:   # MTP: the draft token shares 5 of 8 experts with the target token
            prev = ids[-1]; keep = prev[torch.randperm(TOPK, generator=g)[:5]]
            rest = [x for x in torch.randperm(E, generator=g).tolist() if x not in prev.tolist()][:TOPK - 5]
            ids.append(torch.cat([keep, torch.tensor(rest)]))
        elif mode == "skew":   # all tokens draw from 40 experts: many rows per expert (multi-chunk path)
            ids.append(torch.randperm(40, generator=g)[:TOPK])
        elif mode == "hot" and i % 2 == 0:   # every other token uses experts 0-7: one row per such token on each
            ids.append(torch.arange(TOPK))
        else:
            ids.append(torch.randperm(E, generator=g)[:TOPK])
    ids = torch.stack(ids).flatten()
    return torch.bincount(ids, minlength=E).to(torch.int32)


def call(impl, A, b, s, rows, D, N, K):
    if impl == "cutlass":
        torch.ops._xpu_C.cutlass_grouped_gemm_interface(ptr_A=A, ptr_A_scale=None, ptr_B=b, ptr_B_scale=s, ptr_bias=None,
                                                        ptr_D=D, rows_per_expert=rows, N=N, K=K, num_experts=E)
    elif impl == "stock":
        torch.ops.b70_moe.gemv(A, b, s, rows, D, N, K, E, GS, 4, True)
    else:
        torch.ops.b70_moe2.gemv(A, b, s, rows, D, N, K, E, GS, int(impl[1:]))


def run(t, mode):
    rows_n = t * TOPK
    rows = route(t, mode).to(dev)
    A1 = torch.randn(rows_n, H, generator=g).to(torch.bfloat16).to(dev)
    A2 = (torch.randn(rows_n, I, generator=g) * 0.3).to(torch.bfloat16).to(dev)
    out = {}
    ref = None
    for impl in IMPLS:
        D1 = torch.zeros(rows_n, 2 * I, dtype=torch.bfloat16, device=dev)
        D2 = torch.zeros(rows_n, H, dtype=torch.bfloat16, device=dev)

        def step():
            for lay in W:
                call(impl, A1, *lay["up"], rows, D1, 2 * I, H)
                call(impl, A2, *lay["down"], rows, D2, H, I)
        try:
            step(); torch.xpu.synchronize()
            if impl == "cutlass":
                ref = (D1.clone(), D2.clone())
            elif ref is not None:
                err = []
                for d, r in zip((D1, D2), ref):
                    rel = (d.float() - r.float()).norm(dim=1) / r.float().norm(dim=1).clamp(min=1e-6)
                    err.append(float(rel.max()))
                out[f"{impl}_err"] = [round(x, 5) for x in err]
            gr = torch.xpu.XPUGraph()
            with torch.xpu.graph(gr):
                step()
            for _ in range(3):
                gr.replay()
            torch.xpu.synchronize()
            e0, e1 = torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True)
            e0.record()
            for _ in range(REPS):
                gr.replay()
            e1.record(); torch.xpu.synchronize()
            out[impl] = round(e0.elapsed_time(e1) / REPS / L * 1000, 1)   # us per layer (up + down)
            del gr
            if os.environ.get("SPLIT") == "1":   # also time up and down alone
                for part in ("up", "down"):
                    gp = torch.xpu.XPUGraph()
                    with torch.xpu.graph(gp):
                        for lay in W:
                            if part == "up": call(impl, A1, *lay["up"], rows, D1, 2 * I, H)
                            else: call(impl, A2, *lay["down"], rows, D2, H, I)
                    for _ in range(3): gp.replay()
                    torch.xpu.synchronize(); e0.record()
                    for _ in range(REPS): gp.replay()
                    e1.record(); torch.xpu.synchronize()
                    out[f"{impl}_{part}"] = round(e0.elapsed_time(e1) / REPS / L * 1000, 1)
                    del gp
        except Exception as ex:
            out[impl] = None; out[f"{impl}_error"] = repr(ex)[:300]
    act = int((rows > 0).sum()); mx = int(rows.max())
    rec = {"tokens": t, "rows": rows_n, "routing": mode, "active_experts": act, "max_rows_per_expert": mx,
           "ideal_us": round(act * 1.5 * 2**20 / 608e9 * 1e6, 1), **out}
    return rec


fo = open(sys.argv[1], "a")
for mode in ROUTING:
    for t in TOKENS:
        rec = run(t, mode)
        print(json.dumps(rec), flush=True); fo.write(json.dumps(rec) + "\n"); fo.flush()
print("BENCH_DONE", flush=True)
