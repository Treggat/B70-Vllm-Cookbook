"""Stop the KV-offload partial-tail scan at the first PENDING boundary (2026-12-12, Claude).

Why: while a disk->RAM promotion is in flight, OffloadingConnectorScheduler._lookup_partial_tail_hit walks every
64-token boundary from the top of the prompt down to the confirmed prefix on EVERY scheduler step. The top boundary is
"pending" (present, not readable yet), so the loop does not return and keeps going: ~11,500 boundaries x several key
lookups for a 736k prompt = 0.2-0.4 s per step, 72% of engine time during a restore (py-spy, 434k restore).
A pending boundary is the best hit there is; anything lower reuses less. So stop there and let the request wait.

Gate: B70_OFFLOAD_TAIL_BREAK (default 1; 0 restores upstream behaviour).
usage: python patch_offload_tailscan.py <engine>/src/vllm
"""
import os, py_compile, shutil, sys

root = sys.argv[1]
path = os.path.join(root, "distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py")
src = open(path, encoding="utf-8").read()
if "B70_OFFLOAD_TAIL_BREAK" in src:
    print("already patched"); sys.exit(0)

anchor = """                req_status.partial_tail_boundary = boundary
                return boundary - local_tokens
            pending |= boundary_pending
"""
assert src.count(anchor) == 1, "anchor not found exactly once"
new = anchor + """            if boundary_pending and _B70_TAIL_BREAK:
                # [B70] the best boundary is in flight: wait for it, do not rescan the whole prompt every step.
                break
"""
src = src.replace(anchor, new)

imp = "\nimport os as _b70_os\n_B70_TAIL_BREAK = _b70_os.environ.get(\"B70_OFFLOAD_TAIL_BREAK\", \"1\") != \"0\"\n"
# module-level global, looked up at call time, so the end of the file is a safe place for it
src = src.rstrip("\n") + "\n\n" + imp.lstrip("\n")

shutil.copy2(path, path + ".bak-tailscan")
tmp = path + ".tmp"
open(tmp, "w", encoding="utf-8").write(src)
py_compile.compile(tmp, doraise=True)
os.replace(tmp, path)
print("patched", path)
