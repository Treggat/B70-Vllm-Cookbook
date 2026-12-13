"""Table dispatch to b70_moe2::gemv (kernels/moe_int4_gemv2.sycl) in vllm_xpu_kernels/fused_moe_interface.py, on top of
riceharvest's patch_moe_gemv.py (apply that one first; it adds _b70_grouped_gemm).
Gate: B70_MOE2=1, library at $B70_MOE2_SO. B70_MOE2_TABLE = comma list of maxrows:variant[@maxK], first match wins,
rows = A.shape[0] (fixed per graph capture size), default "32:1,64:63" (scalar variant 1 up to 32 rows, XMX variant 63
up to 64); anything else falls through to the older path (B70_MOE_GEMV) and then to the stock CUTLASS grouped GEMM.
Needs bf16 activations, int4 experts with group size 128, K % 512 == 0, N % 64 == 0, 64-byte aligned weights.
B70_MOE_GEMV_CHECK=1 (eager mode only) also runs CUTLASS and dumps any row with more than 1% relative error to
$B70_MOE_GEMV_CHECK_DIR (prints "[B70] MOE2 MISMATCH"), and prints a running maximum every 2,000 calls.
Run with the serving venv's python. Idempotent. Backup: fused_moe_interface.py.pre-moe2 beside the file."""
import os, pathlib, shutil, sys
MARK = "# B70_MOE2"
import vllm_xpu_kernels
P = pathlib.Path(vllm_xpu_kernels.__file__).parent / "fused_moe_interface.py"
assert os.stat(P).st_nlink == 1, "file is hard-linked to another venv: copy it first"
s = P.read_text()
if MARK in s:
    print("already", P); sys.exit(0)
assert "# B70_MOE_GEMV" in s, "patch_moe_gemv.py must be applied first"
bak = P.with_name(P.name + ".pre-moe2")
if not bak.exists():
    shutil.copy2(P, bak)
SETUP = MARK + '''
_B70_MOE2 = _b70os.environ.get("B70_MOE2") == "1"
_B70_MOE2_TABLE = []
if _B70_MOE2:
    torch.ops.load_library(_b70os.environ["B70_MOE2_SO"])
    try:
        @torch.library.register_fake("b70_moe2::gemv")
        def _b70_gemv2_fake(A, B, S, rows, D, N, K, E, G, variant):
            return None
    except Exception:
        pass
    for _it in _b70os.environ.get("B70_MOE2_TABLE", "32:1,64:63").split(","):
        _r, _v = _it.strip().split(":")
        _v, _k = (_v.split("@") + ["1000000000"])[:2]
        _B70_MOE2_TABLE.append((int(_r), int(_v), int(_k)))
    print(f"[B70] MOE2 table {_B70_MOE2_TABLE}", flush=True)


def _b70_moe2_pick(A, B, S, D, kw, N, K):
    if not (_B70_MOE2 and kw.get("ptr_A_scale") is None and kw.get("ptr_bias") is None and S is not None
            and S.dim() == 3 and A.dtype == torch.bfloat16 and S.dtype == A.dtype and D.dtype == A.dtype
            and A.shape[0] >= 1 and K % 512 == 0 and N % 64 == 0 and S.shape[-1] * 128 == K
            and A.is_contiguous() and B.is_contiguous() and S.is_contiguous() and D.is_contiguous()
            and B.data_ptr() % 64 == 0):
        return None
    for r, v, kmax in _B70_MOE2_TABLE:
        if A.shape[0] <= r and K <= kmax:
            return v
    return None


def _b70_moe2_check(kw, A, B, S, D, N, K, E, v):
    ref = torch.empty_like(D); kw2 = dict(kw); kw2["ptr_D"] = ref
    torch.ops._xpu_C.cutlass_grouped_gemm_interface(**kw2)
    rel = ((D.float() - ref.float()).norm(dim=1) / ref.float().norm(dim=1).clamp(min=1e-6))
    global _B70_NCHK2, _B70_MAXREL2
    _B70_NCHK2 = globals().get("_B70_NCHK2", 0) + 1
    mx = float(rel.max()); _B70_MAXREL2 = max(globals().get("_B70_MAXREL2", 0.0), mx)
    if _B70_NCHK2 % 2000 == 0:
        print(f"[B70] MOE2 check {_B70_NCHK2} calls, max_row_rel so far {_B70_MAXREL2:.3g}", flush=True)
    if bool(torch.isnan(D).any()) or mx > 1e-2:
        rows = kw["rows_per_expert"]; ex = torch.nonzero(rows).flatten()
        fn = _b70os.path.join(_b70os.environ.get("B70_MOE_GEMV_CHECK_DIR", "/tmp"), f"b70_moe2_mismatch_{_B70_NCHK2}.pt")
        torch.save({"A": A.cpu(), "rows": rows.cpu(), "experts": ex.cpu(), "B": B[ex].cpu(), "S": S[ex].cpu(), "D": D.cpu(),
                    "ref": ref.cpu(), "N": N, "K": K, "E": E, "variant": v, "rel": rel.cpu()}, fn)
        print(f"[B70] MOE2 MISMATCH call {_B70_NCHK2} v={v} rows={A.shape[0]} N={N} K={K} max_row_rel={mx:.3g} "
              f"nan={bool(torch.isnan(D).any())} -> {fn}", flush=True)


'''
a = "def _b70_grouped_gemm(is_int4, **kw):"
assert s.count(a) == 1
s = s.replace(a, SETUP + a, 1)
b = '    K, N, E = kw["K"], kw["N"], kw["num_experts"]\n'
assert s.count(b) == 1
DISPATCH = b + '''    if is_int4 and _B70_MOE2:
        _v = _b70_moe2_pick(A, B, S, D, kw, N, K)
        if _v is not None:
            torch.ops.b70_moe2.gemv(A, B, S, kw["rows_per_expert"], D, N, K, E, 128, _v)
            if _b70os.environ.get("B70_MOE_GEMV_CHECK") == "1":
                _b70_moe2_check(kw, A, B, S, D, N, K, E, _v)
            return
'''
s = s.replace(b, DISPATCH, 1)
P.write_text(s)
print("patched", P)
