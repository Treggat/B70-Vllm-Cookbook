"""RTN int4 (symmetric, group 128, AutoRound/GPTQ packing like the target's routed experts) of the Qwen4-35B-A3B MTP
routed experts. Everything else in the MTP layer stays BF16. Writes a small draft folder that vLLM loads through
--speculative-config {"method":"mtp","model":OUT_DIR,...}; embed_tokens and lm_head are shared from the target.
Adapted from the Nemotron recipe's quant_mtp_rtn.py (which writes compressed-tensors).
usage: python quant_qwen4_mtp.py SRC_MODEL_DIR OUT_DIR [CONFIG_DIR]
  SRC_MODEL_DIR  any folder whose safetensors hold the mtp.* tensors, in either layout: one tensor per expert
                 (mtp...experts.N.gate_proj.weight) or Qwen's official stacked layout (mtp...experts.gate_up_proj).
  CONFIG_DIR     where config.json and the tokenizer files come from (default SRC_MODEL_DIR); pass the served
                 checkpoint when SRC_MODEL_DIR only holds the official MTP shards.
"""
import glob
import json
import os
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

G = 128
src, dst = sys.argv[1], sys.argv[2]
cfg_dir = sys.argv[3] if len(sys.argv) > 3 else src
os.makedirs(dst, exist_ok=True)


def quantize(w):
    """w [out, in] -> GPTQ v1 tensors: qweight [in/8, out] int32, qzeros [in/G, out/8] int32, scales [in/G, out] f16."""
    out_f, in_f = w.shape
    wt = w.float().t().contiguous()  # [in, out]
    g = wt.view(in_f // G, G, out_f)
    scale = (g.abs().amax(dim=1) / 7.5).to(torch.float16)  # [in/G, out]
    s = scale.float().clamp_min(1e-8).unsqueeze(1)
    q = torch.round(g / s).clamp_(-8, 7)  # signed
    deq = (q * s).view(in_f, out_f)
    err = ((deq - wt).norm() / wt.norm()).item()
    u = (q + 8).to(torch.int64).view(in_f // 8, 8, out_f)  # unsigned nibbles, zero point 8
    packed = torch.zeros(in_f // 8, out_f, dtype=torch.int64)
    for j in range(8):
        packed |= u[:, j, :] << (4 * j)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    # GPTQ v1 stores zero_point - 1 (7 for the symmetric zero point 8), as the target checkpoint does (0x77777777)
    qzeros = torch.full((in_f // G, out_f // 8), 0x77777777, dtype=torch.int32)
    return packed, qzeros, scale, err


out = {}
errs = []
nq = nk = 0
mtp_file = None
for fn in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
    with safe_open(fn, "pt") as f:
        keys = [k for k in f.keys() if k.startswith("mtp.")]
        if not keys:
            continue
        mtp_file = fn
        for k in keys:
            t = f.get_tensor(k)
            if k.endswith(".mlp.experts.gate_up_proj") or k.endswith(".mlp.experts.down_proj"):
                # official Qwen layout: experts stacked, gate_up_proj [E, 2*inter, hidden] = gate rows then up rows
                b = k.rsplit(".", 1)[0]
                parts = ([("gate_proj", lambda w: w[: w.shape[0] // 2]), ("up_proj", lambda w: w[w.shape[0] // 2:])]
                         if k.endswith("gate_up_proj") else [("down_proj", lambda w: w)])
                for i in range(t.shape[0]):
                    for pname, pick in parts:
                        qw, qz, sc, e = quantize(pick(t[i]).contiguous())
                        base = f"{b}.{i}.{pname}"
                        out[base + ".qweight"], out[base + ".qzeros"], out[base + ".scales"] = qw, qz, sc
                        errs.append(e)
                        nq += 1
            elif ".mlp.experts." in k and k.endswith("_proj.weight") and t.dim() == 2:
                base = k[: -len(".weight")]
                qw, qz, sc, e = quantize(t)
                out[base + ".qweight"], out[base + ".qzeros"], out[base + ".scales"] = qw, qz, sc
                errs.append(e)
                nq += 1
            else:
                out[k] = t.contiguous()
                nk += 1
assert mtp_file and nq, "no mtp expert tensors found"
assert max(errs) < 0.2, max(errs)
save_file(out, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"})
for fn in os.listdir(cfg_dir):
    p = os.path.join(cfg_dir, fn)
    if os.path.isfile(p) and not fn.endswith(".safetensors") and fn not in ("config.json", "model.safetensors.index.json",
                                                                            "quantization_config.json", "README.md"):
        if os.path.getsize(p) < 64 * 2**20:
            shutil.copy2(p, os.path.join(dst, fn))
cfg = json.load(open(os.path.join(cfg_dir, "config.json")))
qc = cfg["quantization_config"]
E = {"bits": 4, "group_size": G, "sym": True, "data_type": "int"}
qc["block_name_to_quantize"] = "b70.no.block"  # nothing is quantized unless listed below
qc["extra_config"] = {"mlp.experts": dict(E), "experts.routed_experts": dict(E)}
json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
sz = os.path.getsize(os.path.join(dst, "model.safetensors")) / 2**30
print("MTP_QUANT_DONE quantized", nq, "kept", nk, "rel err min/mean/max",
      round(min(errs), 4), round(sum(errs) / len(errs), 4), round(max(errs), 4), "size GiB", round(sz, 3))
