"""Make vLLM 0.32's TurboQuant KV-cache backend correct when a drafter runs inside XPU graphs.

Fault: the backend declares AttentionCGSupport.UNIFORM_BATCH but registers supports_spec_as_decode=False, so a
speculative-decoding step (1 + k query tokens per request) takes the PREFILL path. That path iterates per request in
Python over CPU copies of seq_lens / query_start_loc; inside a captured graph those are frozen at capture time
(seq_lens = 1), so the replayed graph attends to no cached context and the model writes garbage (our graded test:
6 of 700). Eager mode with a drafter, and graphs without a drafter, are both fine.

Fix (gate B70_TQ_SPEC_DECODE=1, inert without it): register spec-as-decode, and in _decode_attention expand the batch
so that every query token is its own decode row: row t of request r attends to seq_len[r] minus the tokens of r that
come after t, with r's block table. The K/V of the step's own tokens are already in the cache (do_kv_cache_update runs
first), so this is the computation a one-token decode does. Tensor ops only, so it is safe inside a graph. The decode
workspace is reserved for max_num_seqs * (1 + k) rows.

usage: VLLM_SRC=/path/to/src/vllm python patch_tq_spec_decode.py     (VLLM_SRC = the vllm package folder)
Idempotent. Backup: turboquant_attn.py.pre-tqspec beside the file."""
import os, pathlib, shutil, sys
P = pathlib.Path(os.environ["VLLM_SRC"]) / "v1/attention/backends/turboquant_attn.py"
MARK = "# B70_TQ_SPEC_DECODE"
assert os.stat(P).st_nlink == 1, "file is hard-linked to another tree: copy it first"
s = P.read_text()
if MARK in s:
    print("already", P); sys.exit(0)
bak = P.with_name(P.name + ".pre-tqspec")
if not bak.exists():
    shutil.copy2(P, bak)


def sub(old, new, count=1):
    global s
    assert s.count(old) == count, f"anchor found {s.count(old)}x, expected {count}: {old[:70]!r}"
    s = s.replace(old, new)


# 1. gate flag after the imports
sub("from vllm.v1.attention.backends.utils import split_decodes_and_prefills\n",
    "from vllm.v1.attention.backends.utils import split_decodes_and_prefills\n\n"
    + MARK + ": treat speculative-decoding query tokens as decode rows (patches/patch_tq_spec_decode.py, B70 vLLM Cookbook)\n"
    "import os as _b70os\n_B70_TQ_SPEC = _b70os.environ.get(\"B70_TQ_SPEC_DECODE\") == \"1\"\n")

# 2. builder: spec-as-decode threshold
sub("        self._init_reorder_batch_threshold(1, supports_spec_as_decode=False)\n",
    "        self._init_reorder_batch_threshold(1, supports_spec_as_decode=_B70_TQ_SPEC)\n")

# 3. workspace: one decode row per query token
sub("        max_num_reqs = scheduler_config.max_num_seqs\n        num_heads = model_config.get_num_attention_heads(parallel_config)\n",
    "        max_num_reqs = scheduler_config.max_num_seqs\n"
    "        if _B70_TQ_SPEC:\n"
    "            max_num_reqs = max_num_reqs * max(1, self.reorder_batch_threshold or 1)\n"
    "            _sizes = self.vllm_config.compilation_config.cudagraph_capture_sizes\n"
    "            if _sizes:\n"
    "                max_num_reqs = max(max_num_reqs, int(max(_sizes)))\n"
    "        num_heads = model_config.get_num_attention_heads(parallel_config)\n")

# 4. build: a batch is a prefill batch only if it holds a request above the decode threshold
sub("            is_prefill=(cam.max_query_len > 1),\n",
    "            is_prefill=(num_prefills > 0) if _B70_TQ_SPEC else (cam.max_query_len > 1),\n")

# 5. decode: one row per query token
sub("        B = query.shape[0]\n        D = self.head_size\n        S = self.max_num_kv_splits\n",
    "        B = query.shape[0]\n"
    "        if _B70_TQ_SPEC:\n"
    "            # row t of request r: context = seq_len[r] minus the tokens of r that come after t\n"
    "            _qsl = attn_metadata.query_start_loc\n"
    "            _R = _qsl.shape[0] - 1\n"
    "            _tok = torch.arange(B, device=query.device, dtype=_qsl.dtype)\n"
    "            _ends = _qsl[1 : _R + 1]\n"
    "            _req = (_tok.unsqueeze(1) >= _ends.unsqueeze(0)).sum(dim=1).clamp(max=_R - 1)\n"
    "            _ctx = attn_metadata.seq_lens[:_R].index_select(0, _req).to(_qsl.dtype) - (\n"
    "                _ends.index_select(0, _req) - 1 - _tok\n"
    "            )\n"
    "            attn_metadata = replace(\n"
    "                attn_metadata,\n"
    "                seq_lens=_ctx.clamp(min=1).to(attn_metadata.seq_lens.dtype),\n"
    "                block_table=attn_metadata.block_table[:_R].index_select(0, _req),\n"
    "            )\n"
    "        D = self.head_size\n        S = self.max_num_kv_splits\n")

P.write_text(s)
import py_compile
py_compile.compile(str(P), doraise=True)
print("patched", P)
