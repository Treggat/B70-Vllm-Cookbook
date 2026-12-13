"""RTN int4 (sym, group 128, compressed-tensors pack-quantized, per-expert keys like the target) of Tiel-Coder MTP
routed experts. Everything else in the MTP head stays BF16. Adapted from the Nemotron recipe quant_mtp_rtn.py.
usage: python quant_tiel_mtp.py SRC_MODEL_DIR OUT_DIR"""
import json, os, shutil, sys, glob
import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32, unpack_from_int32
from safetensors import safe_open
from safetensors.torch import save_file

G = 128
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)


def quantize(w):
    out, inp = w.shape
    g = w.float().view(out, inp // G, G)
    scale = (g.abs().amax(dim=-1) / 7.5).to(torch.bfloat16)
    s = scale.float().clamp_min(torch.finfo(torch.bfloat16).tiny).unsqueeze(-1)
    q = torch.round(g / s).clamp_(-8, 7).to(torch.int8).view(out, inp)
    return pack_to_int32(q, 4), scale


def put(out, base, w, errs):
    packed, scale = quantize(w)
    if len(errs) < 4:
        q = unpack_from_int32(packed, 4, torch.Size(w.shape))
        deq = (q.float().view(w.shape[0], -1, G) * scale.float().unsqueeze(-1)).view(w.shape)
        errs.append(round(((deq - w.float()).norm() / w.float().norm()).item(), 4))
    out[base + ".weight_packed"] = packed; out[base + ".weight_scale"] = scale
    out[base + ".weight_shape"] = torch.tensor(list(w.shape), dtype=torch.int64)


out = {}; errs = []; nq = nk = 0
with safe_open(os.path.join(src, "model-mtp.safetensors"), "pt") as f:
    for k in f.keys():
        t = f.get_tensor(k)
        if k.endswith(".mlp.experts.gate_up_proj"):
            b = k[: -len(".gate_up_proj")]; half = t.shape[1] // 2
            for i in range(t.shape[0]):
                put(out, f"{b}.{i}.gate_proj", t[i, :half].contiguous(), errs)
                put(out, f"{b}.{i}.up_proj", t[i, half:].contiguous(), errs); nq += 2
        elif k.endswith(".mlp.experts.down_proj"):
            b = k[: -len(".down_proj")]
            for i in range(t.shape[0]):
                put(out, f"{b}.{i}.down_proj", t[i].contiguous(), errs); nq += 1
        else:
            out[k] = t.contiguous(); nk += 1
for fn in glob.glob(os.path.join(src, "*.safetensors")):
    with safe_open(fn, "pt") as f:
        for k in f.keys():
            if k.endswith("embed_tokens.weight") or k == "lm_head.weight":
                out[k] = f.get_tensor(k).contiguous(); nk += 1; print("kept", k, tuple(out[k].shape))
assert all(e < 0.2 for e in errs), errs
save_file(out, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"})
for n in ("generation_config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
          "preprocessor_config.json", "processor_config.json"):
    if os.path.exists(os.path.join(src, n)): shutil.copy2(os.path.join(src, n), os.path.join(dst, n))
cfg = json.load(open(os.path.join(src, "config.json")))
ig = [x for x in cfg["quantization_config"]["ignore"] if "mtp" not in x]
ig += ["re:.*self_attn.*", "re:.*shared_expert.*", "re:.*[.]fc$", "re:^fc$"]
cfg["quantization_config"]["ignore"] = ig
json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
sz = os.path.getsize(os.path.join(dst, "model.safetensors")) / 2**30
print("MTP_QUANT_DONE quantized", nq, "kept", nk, "rel err", errs, "size GiB", round(sz, 3), "ignore", ig)
