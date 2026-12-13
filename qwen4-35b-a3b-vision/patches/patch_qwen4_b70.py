"""B70 patches for Qwen4-35B-A3B on vLLM main (qwen4_exp XPU backend), 2026-12-11.
  1. B70_EMBED_UVA=1          embed_tokens through the UVA offloader (pinned host RAM, rows gathered over PCIe).
                              Needs --cpu-offload-gb 2 --cpu-offload-params embed_tokens.
  2. B70_TARGET_LMHEAD_FP8=1  target lm_head in fp8 e4m3 with a per-row scale (riceharvest's helper, MIT), fp16 freed.
Both are off unless their env var is 1. Idempotent, fail-closed, keeps a .bak-b70 of each file it changes.
usage: VLLM_SRC=<the vllm package folder> python patch_qwen4_b70.py
"""
import os
import pathlib
import sys

R = pathlib.Path(os.environ["VLLM_SRC"])
MODEL = R / "models/qwen4_exp/xpu/model.py"
LOGITS = R / "model_executor/layers/logits_processor.py"
HELPER_PATH = R / "models/qwen4_exp/xpu/b70_target_lmhead_fp8.py"

HELPER = '''"""B70 target lm_head fp8 helper (written by patch_qwen4_b70.py; riceharvest/b70-qwen38-cookbook, MIT)."""
import os
import torch


@torch.no_grad()
def convert(model) -> None:
    if os.environ.get("B70_TARGET_LMHEAD_FP8") != "1":
        return
    head = getattr(model, "lm_head", None)
    if head is None or getattr(head, "_b70_fp8", None) is not None:
        return
    W = getattr(head, "weight", None)
    if W is None or W.dim() != 2 or W.numel() == 0 or W.dtype not in (torch.float16, torch.bfloat16):
        return
    if getattr(head, "tp_size", 1) != 1:
        print("[B70] target fp8 head: TP>1, skipped", flush=True)
        return
    W = W.data
    V, K = W.shape
    Wq = torch.empty((V, K), dtype=torch.float8_e4m3fn, device=W.device)
    sc = torch.empty(V, dtype=torch.float32, device=W.device)
    for i in range(0, V, 8192):
        w = W[i:i + 8192].float()
        s = w.abs().amax(dim=1).clamp(min=1e-8) / 448.0
        sc[i:i + 8192] = s
        Wq[i:i + 8192] = (w / s[:, None]).to(torch.float8_e4m3fn)
    head._b70_fp8 = (Wq.t(), sc)
    head.weight = torch.nn.Parameter(torch.empty((0, K), dtype=W.dtype, device=W.device), requires_grad=False)
    del W
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()
    print(f"[B70] target lm_head fp8: {V}x{K}, fp16 freed", flush=True)


def logits(head, x: torch.Tensor) -> torch.Tensor:
    Wt, sc = head._b70_fp8
    flat = x.reshape(-1, x.shape[-1])
    out = torch.ops._xpu_C.fp8_gemm_w8a16(flat, Wt, sc, None)
    return out.reshape(*x.shape[:-1], Wt.shape[1])
'''


def patch(p, mark, pairs):
    s = p.read_text()
    if mark in s:
        print("already", p.name, mark)
        return
    for old, new, want in pairs:
        n = s.count(old)
        if n != want:
            sys.exit(f"anchor count {n} != {want} in {p}: {old[:70]!r}")
        s = s.replace(old, new)
    compile(s, str(p), "exec")
    bak = p.with_name(p.name + ".bak-b70")
    if not bak.exists():
        bak.write_text(p.read_text())
    p.write_text(s)
    print("patched", p.name, mark)


# 1. embed_tokens through the UVA offloader
EMB_OLD = ("            self.embed_tokens = VocabParallelEmbedding(\n"
           "                self.vocab_size, config.hidden_size\n"
           "            )\n")
EMB_NEW = EMB_OLD + (
    "            # B70_EMBED_UVA\n"
    "            import os as _b70os\n"
    "            if _b70os.environ.get('B70_EMBED_UVA') == '1':\n"
    "                from vllm.model_executor.offloader.base import get_offloader as _b70go\n"
    "                _b70go().wrap_modules(iter([self.embed_tokens]), prefix=f\"{prefix}.embed_tokens\")\n")
patch(MODEL, "# B70_EMBED_UVA", [(EMB_OLD, EMB_NEW, 1)])

# 2. fp8 target lm_head: convert after load_weights (inner CausalLM and outer wrapper; idempotent)
HELPER_PATH.write_text(HELPER)
LW_OLD = "        return loader.load_weights(weights, mapper=mapper)\n"
LW_NEW = ("        _b70_loaded = loader.load_weights(weights, mapper=mapper)  # B70_TARGET_FP8\n"
          "        from vllm.models.qwen4_exp.xpu.b70_target_lmhead_fp8 import convert as _b70_cv\n"
          "        if not hasattr(self, 'lm_head') or any(n.endswith('lm_head.weight') for n in _b70_loaded):\n"
          "            _b70_cv(self if hasattr(self, 'lm_head') else getattr(self, 'language_model', self))\n"
          "        return _b70_loaded\n")
patch(MODEL, "# B70_TARGET_FP8", [(LW_OLD, LW_NEW, 2)])

LG_OLD = '        """Project hidden states through the lm_head, honoring head_dtype."""\n'
LG_NEW = LG_OLD + ('        if getattr(lm_head, "_b70_fp8", None) is not None:  # B70_TARGET_FP8\n'
                   '            from vllm.models.qwen4_exp.xpu.b70_target_lmhead_fp8 import logits as _b70_lg\n'
                   '            return _b70_lg(lm_head, hidden_states)\n')
patch(LOGITS, "# B70_TARGET_FP8", [(LG_OLD, LG_NEW, 1)])
# 3. B70_PLE_MMAP=1: with --engram-config.disk_offload true, read n-gram rows through the loader's mmap views
#    instead of one preadv per row (21.7% of the step at 10 streams on a FUSE share). Rows stay in the page cache,
#    which the kernel can reclaim, unlike the 19 GiB the pinned host table holds.
NGRAM = R / "models/qwen4_exp/xpu/ngram_embedding.py"
BIND_OLD = "        self._shards.clear()\n        self._bound = True\n"
BIND_NEW = ("        import os as _b70os  # B70_PLE_MMAP\n"
            "        self._b70_views = ({n: dict(s) for n, s in self._shards.items()}\n"
            "                           if _b70os.environ.get('B70_PLE_MMAP') == '1' else None)\n") + BIND_OLD
READ_OLD = "        fds, bases = self._sources[name]\n        page, row_bytes = mmap.PAGESIZE, rows.shape[1]\n"
READ_NEW = ("        _b70v = getattr(self, '_b70_views', None)  # B70_PLE_MMAP\n"
            "        if _b70v is not None:\n"
            "            _b70sh = _b70v[name]\n"
            "            for _b70s in shard.unique().tolist():\n"
            "                _b70m = shard == _b70s\n"
            "                rows[_b70m] = _b70sh[_b70s][local[_b70m]]\n"
            "            return\n") + READ_OLD
patch(NGRAM, "# B70_PLE_MMAP", [(BIND_OLD, BIND_NEW, 1), (READ_OLD, READ_NEW, 1)])
# (measured 2026-12-11: slower than preadv through a FUSE share, 42/101/169 t/s cold; leave B70_PLE_MMAP unset there.)

# 4. B70_PLE_CACHE_SLOTS=N: direct-mapped host cache of N n-gram rows in front of the disk reads (disk_offload true).
#    N=4194304 holds 512 MiB per plane. A hit costs no syscall; a miss is read as before and stored.
DEF_OLD = ("    def _read_rows(\n        self,\n        name: str,\n        shard: torch.Tensor,\n"
           "        local: torch.Tensor,\n        rows: torch.Tensor,\n    ) -> None:\n"
           '        """Read one plane\'s rows for sorted distinct ids into `rows`."""\n')
DEF_NEW = ("    def _read_rows(self, name, shard, local, rows) -> None:  # B70_PLE_CACHE\n"
           "        import os as _b70os\n"
           "        _m = getattr(self, '_b70_cache_slots', None)\n"
           "        if _m is None:\n"
           "            _m = self._b70_cache_slots = int(_b70os.environ.get('B70_PLE_CACHE_SLOTS', '0'))\n"
           "            self._b70_cache = {}\n"
           "            self._b70_stats = [0, 0]\n"
           "        if not _m or not shard.numel():\n"
           "            return self._b70_read_plain(name, shard, local, rows)\n"
           "        gid = shard * self._shard_size + local\n"
           "        c = self._b70_cache.get(name)\n"
           "        if c is None:\n"
           "            c = self._b70_cache[name] = (torch.full((_m,), -1, dtype=torch.long),\n"
           "                                          torch.empty((_m, rows.shape[1]), dtype=torch.uint8))\n"
           "        slot = gid % _m\n"
           "        hit = c[0][slot] == gid\n"
           "        nhit = int(hit.sum())\n"
           "        self._b70_stats[0] += nhit\n"
           "        self._b70_stats[1] += gid.numel() - nhit\n"
           "        if nhit:\n"
           "            rows[hit] = c[1][slot[hit]]\n"
           "        if nhit == gid.numel():\n"
           "            return\n"
           "        miss = ~hit\n"
           "        sub = torch.empty((gid.numel() - nhit, rows.shape[1]), dtype=torch.uint8)\n"
           "        self._b70_read_plain(name, shard[miss], local[miss], sub)\n"
           "        rows[miss] = sub\n"
           "        c[0][slot[miss]] = gid[miss]\n"
           "        c[1][slot[miss]] = sub\n"
           "        if (self._b70_stats[0] + self._b70_stats[1]) % 200000 < gid.numel():\n"
           "            print(f'[B70] PLE cache hits {self._b70_stats[0]} misses {self._b70_stats[1]}', flush=True)\n"
           "\n"
           "    def _b70_read_plain(\n        self,\n        name: str,\n        shard: torch.Tensor,\n"
           "        local: torch.Tensor,\n        rows: torch.Tensor,\n    ) -> None:\n"
           '        """Read one plane\'s rows for sorted distinct ids into `rows`."""\n')
patch(NGRAM, "# B70_PLE_CACHE", [(DEF_OLD, DEF_NEW, 1)])
print("QWEN4_B70_PATCH_DONE")
