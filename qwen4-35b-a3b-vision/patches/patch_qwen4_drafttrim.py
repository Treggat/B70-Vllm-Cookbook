#!/usr/bin/env python3
"""patch_qwen4_drafttrim.py [VLLM_PACKAGE_DIR]: MTP draft logits from a trimmed vocabulary, for our fp8 target head.

Idea and anchor from Vcvzgbzz/qwen4-35b-3Ab-b70-cookbook patches/draft_vocab_trim.py (commit 0da6191). That patch reads
head.weight / head.weight_scale (BF16 head or vLLM's online fp8 head). Our seat runs patch_qwen4_b70.py's fp8 head
(B70_TARGET_LMHEAD_FP8=1: head._b70_fp8 = (Wq.t(), per-row scale), head.weight emptied), which it cannot see, so this
is the same trim on top of our layout. Requires patch_qwen4_b70.py applied first.

Gate: B70_DRAFT_VOCAB=<ids to keep> (e.g. 98304); unset or 0 = stock path. B70_DRAFT_SPECIALS_START (default 248044).
The draft scores only the kept rows; every other id gets -inf. The full-vocab target still verifies every token, so
output is unchanged and only acceptance can move. Backups: mtp.py.bak-drafttrim, b70_target_lmhead_fp8.py.bak-drafttrim.
"""
import os
import shutil
import sys

pkg = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(__import__("vllm").__file__)
xpu = os.path.join(pkg, "models", "qwen4_exp", "xpu")
mtp = os.path.join(xpu, "mtp.py")
helper = os.path.join(xpu, "b70_target_lmhead_fp8.py")

ADD = r'''

# ---- B70_DRAFT_VOCAB: trimmed head for the MTP drafter (patch_qwen4_drafttrim.py) ----
class _TrimHead:
    """Stands in for the shared lm_head on the draft path; carries a row subset of the fp8 head."""

    def __init__(self, head, fp8, idx, org):
        self.__dict__.update(_head=head, _b70_fp8=fp8, _b70_trim=(idx, org))

    def __getattr__(self, name):
        return getattr(self.__dict__["_head"], name)


@torch.no_grad()
def trimmed_head(model):
    """Proxy head for the drafter, built once; None when the gate is off or the head is not our fp8 head."""
    keep = int(os.environ.get("B70_DRAFT_VOCAB", "0") or 0)
    if keep <= 0:
        return None
    cached = model.__dict__.get("_b70_trim_head", False)
    if cached is not False:
        return cached
    model.__dict__["_b70_trim_head"] = None
    head = model.lm_head
    fp8 = getattr(head, "_b70_fp8", None)
    if fp8 is None:
        print("[B70] draft vocab trim: no fp8 target head (B70_TARGET_LMHEAD_FP8), using the full head", flush=True)
        return None
    Wt, sc = fp8
    org = Wt.shape[1]
    hi = min(int(os.environ.get("B70_DRAFT_SPECIALS_START", "248044")), org)
    if keep >= hi:
        return None
    lo = keep + (-(keep + org - hi)) % 256
    idx = torch.cat([torch.arange(lo), torch.arange(hi, org)]).to(Wt.device)
    wsub = Wt.t().index_select(0, idx).contiguous()      # [kept, hidden], same physical layout as the full head
    ssub = sc.index_select(0, idx).contiguous()
    th = _TrimHead(head, (wsub.t(), ssub), idx, org)
    model.__dict__["_b70_trim_head"] = th
    print(f"[B70] draft vocab trim: {idx.numel()} of {org} rows (fp8), "
          f"{wsub.numel() / 1e9:.2f} GB per draft read", flush=True)
    return th
'''

LG_OLD = ('    out = torch.ops._xpu_C.fp8_gemm_w8a16(flat, Wt, sc, None)\n'
          '    return out.reshape(*x.shape[:-1], Wt.shape[1])\n')
LG_NEW = ('    out = torch.ops._xpu_C.fp8_gemm_w8a16(flat, Wt, sc, None)\n'
          '    trim = getattr(head, "_b70_trim", None)  # B70_DRAFT_VOCAB\n'
          '    if trim is not None:\n'
          '        full = out.new_full((flat.shape[0], trim[1]), float("-inf"))\n'
          '        full.index_copy_(1, trim[0], out)\n'
          '        return full.reshape(*x.shape[:-1], trim[1])\n'
          '    return out.reshape(*x.shape[:-1], Wt.shape[1])\n')

MTP_OLD = ('            "lm_head must be shared from the target model before inference"\n'
           '        )\n'
           '        return self.logits_processor(self.lm_head, hidden_states)\n')
MTP_NEW = ('            "lm_head must be shared from the target model before inference"\n'
           '        )\n'
           '        from vllm.models.qwen4_exp.xpu.b70_target_lmhead_fp8 import trimmed_head  # B70_DRAFT_VOCAB\n'
           '        return self.logits_processor(trimmed_head(self) or self.lm_head, hidden_states)\n')

assert os.path.exists(helper), f"{helper} missing: apply patch_qwen4_b70.py first"
h = open(helper).read()
m = open(mtp).read()
if "B70_DRAFT_VOCAB" in h and "B70_DRAFT_VOCAB" in m:
    print("already applied")
    sys.exit(0)
assert h.count(LG_OLD) == 1, f"helper anchor found {h.count(LG_OLD)} times"
assert m.count(MTP_OLD) == 1, f"mtp anchor found {m.count(MTP_OLD)} times"
shutil.copy2(helper, helper + ".bak-drafttrim")
shutil.copy2(mtp, mtp + ".bak-drafttrim")
h2 = h.replace(LG_OLD, LG_NEW) + ADD
m2 = m.replace(MTP_OLD, MTP_NEW)
compile(h2, helper, "exec")
compile(m2, mtp, "exec")
open(helper, "w").write(h2)
open(mtp, "w").write(m2)
print("patched", helper, "and", mtp)
