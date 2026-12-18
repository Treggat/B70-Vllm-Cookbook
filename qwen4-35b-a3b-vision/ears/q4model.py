"""Qwen 4 (chwar W4A16-G128-FP8PLE) in plain PyTorch for training through the frozen model.

- routed experts stay int4 (GPTQ v1, sym, g128); one batched unpack per layer, experts bucketed by token
  count, plain bmm (fla kernels handle linear attention when flash-linear-attention is installed);
- the fp8 n-gram (PLE) table stays on disk, read through numpy memmaps;
- the router records its top-k in forward and replays it when checkpointing recomputes a layer.

build(model_dir, device) -> (text model, lm_head, text config).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

AUDIO_START, AUDIO_PAD, AUDIO_END = 248070, 248076, 248071
PREFIX = "model.language_model."


# ---------------------------------------------------------------- int4 experts
SHIFTS = torch.arange(0, 32, 4, dtype=torch.int32)


def unpack_rows(qw: torch.Tensor) -> torch.Tensor:
    """[in/8, out] int32 -> [in, out] int values 0..15 (8 nibbles per int32 along the input dim)."""
    s = SHIFTS.to(qw.device)
    return ((qw.unsqueeze(1) >> s.view(1, -1, 1)) & 0xF).reshape(qw.shape[0] * 8, qw.shape[1])


def unpack_cols(qz: torch.Tensor) -> torch.Tensor:
    """[groups, out/8] int32 -> [groups, out] (8 nibbles per int32 along the output dim)."""
    s = SHIFTS.to(qz.device)
    return ((qz.unsqueeze(-1) >> s.view(1, 1, -1)) & 0xF).reshape(qz.shape[0], qz.shape[1] * 8)


def dequant(qw, qz, sc, zero_offset: int) -> torch.Tensor:
    """Return W as [out, in] in the scales' dtype promoted to bf16 (F.linear layout)."""
    q = unpack_rows(qw)                                  # [in, out]
    z = unpack_cols(qz) + zero_offset                    # [g, out]
    group = q.shape[0] // sc.shape[0]
    w = (q.view(sc.shape[0], group, -1) - z.unsqueeze(1)).to(torch.bfloat16) * sc.to(torch.bfloat16).unsqueeze(1)
    return w.reshape(q.shape[0], -1).t()


def dequant_batched(qw, qz, sc, zero_offset: int) -> torch.Tensor:
    """[n, in/8, out], [n, g, out/8], [n, g, out] -> W as [n, out, in] bf16 (one call for many experts)."""
    s = SHIFTS.to(qw.device)
    n, in8, out = qw.shape
    g = sc.shape[1]
    w = torch.empty(n, in8 * 8, out, dtype=torch.bfloat16, device=qw.device)
    # chunks of experts: the int32 temporaries of a whole layer at once are ~1 GiB each and did not fit at batch 4
    for a in range(0, n, DEQUANT_CHUNK):
        b = min(n, a + DEQUANT_CHUNK)
        q = ((qw[a:b].unsqueeze(2) >> s.view(1, 1, -1, 1)) & 0xF).reshape(b - a, g, -1, out)
        z = ((qz[a:b].unsqueeze(-1) >> s.view(1, 1, 1, -1)) & 0xF).reshape(b - a, g, 1, out) + zero_offset
        w[a:b] = ((q - z).to(torch.bfloat16) * sc[a:b].to(torch.bfloat16).unsqueeze(2)).reshape(b - a, in8 * 8, out)
        del q, z
    return w.transpose(1, 2)


DEQUANT_CHUNK = 32


class DQLinear(torch.autograd.Function):
    """y = x @ W^T with W rebuilt from int4 in forward AND backward, so nothing big is saved."""

    @staticmethod
    def forward(ctx, x, qw, qz, sc, zero_offset):
        w = dequant(qw, qz, sc, zero_offset)
        ctx.save_for_backward(qw, qz, sc)
        ctx.zero_offset = zero_offset
        return x @ w.t()

    @staticmethod
    def backward(ctx, g):
        qw, qz, sc = ctx.saved_tensors
        w = dequant(qw, qz, sc, ctx.zero_offset)
        return g @ w, None, None, None, None


class Int4Experts(nn.Module):
    """Drop-in for Qwen4MoeTextExperts (same forward signature), weights kept packed."""

    zero_offset = 1  # GPTQ v1 stores zero-1 (7 for sym int4); checked at load time

    def __init__(self, num_experts: int, act_fn):
        super().__init__()
        self.num_experts = num_experts
        self.act_fn = act_fn

    grouped = True  # False = the original one-expert-at-a-time loop (kept to check the grouped path)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if self.grouped:
            return self.forward_grouped(hidden_states, top_k_index, top_k_weights)
        return self.forward_loop(hidden_states, top_k_index, top_k_weights)

    def forward_grouped(self, hs, top_k_index, top_k_weights):
        """All hit experts of the layer at once: one batched unpack per projection, tokens sorted by expert
        and padded into [experts, max tokens, hidden], three bmm calls. The unpacked weights are plain
        no-grad tensors; under layer checkpointing they are dropped after forward and rebuilt in backward."""
        T, K = top_k_index.shape
        flat_e = top_k_index.reshape(-1)
        flat_t = torch.arange(T, device=hs.device).repeat_interleave(K)
        flat_w = top_k_weights.reshape(-1)
        keep = flat_e < self.num_experts
        flat_e, flat_t, flat_w = flat_e[keep], flat_t[keep], flat_w[keep]
        order = torch.argsort(flat_e, stable=True)
        e_s, t_s, w_s = flat_e[order], flat_t[order], flat_w[order]
        experts, counts = torch.unique_consecutive(e_s, return_counts=True)
        n = experts.shape[0]
        slot = torch.repeat_interleave(torch.arange(n, device=hs.device), counts)
        starts = torch.cumsum(counts, 0) - counts
        pos = torch.arange(e_s.shape[0], device=hs.device) - torch.repeat_interleave(starts, counts)

        # Padding every expert to the busiest one wastes memory when routing is skewed (one expert took ~1,450 of
        # 2,596 tokens at batch 4 -> 1.45 GiB per bmm). Experts are bucketed by count rounded up to a power of two
        # and each bucket is padded only to its own size: at most 2x waste, ~a dozen bmm groups per layer.
        cap = torch.clamp(torch.pow(2, torch.ceil(torch.log2(counts.float()))), min=8).long()
        caps = cap.tolist()
        bucket_caps = sorted(set(caps))
        bucket_id = torch.tensor([bucket_caps.index(c) for c in caps], device=hs.device)
        local = torch.empty_like(bucket_id)
        for b in range(len(bucket_caps)):
            sel = (bucket_id == b).nonzero().squeeze(1)
            local[sel] = torch.arange(sel.shape[0], device=hs.device)
        a_bucket, a_local = bucket_id[slot], local[slot]
        pieces, where = [], []
        for b, c in enumerate(bucket_caps):
            m = (a_bucket == b).nonzero().squeeze(1)
            ex_b = experts[(bucket_id == b).nonzero().squeeze(1)]
            x = hs.new_zeros(ex_b.shape[0], c, hs.shape[-1]).index_put((a_local[m], pos[m]), hs[t_s[m]])
            with torch.no_grad():
                wg = dequant_batched(self.gate_qw[ex_b], self.gate_qz[ex_b], self.gate_sc[ex_b], self.zero_offset)
                wu = dequant_batched(self.up_qw[ex_b], self.up_qz[ex_b], self.up_sc[ex_b], self.zero_offset)
                wd = dequant_batched(self.down_qw[ex_b], self.down_qz[ex_b], self.down_sc[ex_b], self.zero_offset)
            h = self.act_fn(torch.bmm(x, wg.transpose(1, 2))) * torch.bmm(x, wu.transpose(1, 2))
            y = torch.bmm(h, wd.transpose(1, 2))
            pieces.append(y[a_local[m], pos[m]])
            where.append(m)
        idx = torch.cat(where)
        y = torch.cat(pieces) * w_s[idx, None].to(hs.dtype)
        return torch.zeros_like(hs).index_add(0, t_s[idx], y.to(hs.dtype))

    def forward_loop(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = int(e[0])
            if e == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            x = hidden_states[tok]
            gate = DQLinear.apply(x, self.gate_qw[e], self.gate_qz[e], self.gate_sc[e], self.zero_offset)
            up = DQLinear.apply(x, self.up_qw[e], self.up_qz[e], self.up_sc[e], self.zero_offset)
            h = self.act_fn(gate) * up
            h = DQLinear.apply(h, self.down_qw[e], self.down_qz[e], self.down_sc[e], self.zero_offset)
            h = h * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, h.to(out.dtype))
        return out


# ---------------------------------------------------------------- routing replay
# Gradient checkpointing recomputes each layer in backward. In bf16 the recompute is not bit-identical, so the
# router can pick a different expert for a token or two and checkpoint aborts. The forward pass records each
# router's top-k choice and the recompute reuses it (the weights are recomputed from the same logits, so the
# gradient path is unchanged).
from contextlib import contextmanager

ROUTE = {"mode": None}


@contextmanager
def route_mode(mode):
    old, ROUTE["mode"] = ROUTE["mode"], mode
    try:
        yield
    finally:
        ROUTE["mode"] = old


def route_contexts():
    return route_mode("record"), route_mode("replay")


def install_routing_replay(m):
    """Same ops in forward and recompute (checkpoint compares the saved tensors one by one): softmax, a top-k
    with no autograd, gather. Only where the indices come from differs: fresh in forward, recorded in recompute."""

    def forward(self, hidden_states):
        h = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(h, self.weight)
        probs = torch.softmax(logits, dim=-1, dtype=torch.float)
        with torch.no_grad():
            idx = torch.topk(probs, self.top_k, dim=-1).indices
        routes = self.__dict__.setdefault("_routes", [])
        mode = ROUTE["mode"]
        if mode == "replay" and routes:
            idx = routes.pop(0)
        elif mode == "record":
            routes.append(idx)
        val = probs.gather(1, idx)
        if self.norm_topk_prob:
            val = val / val.sum(dim=-1, keepdim=True)
        return logits, val.to(logits.dtype), idx

    m.Qwen4MoeTextTopKRouter.forward = forward


# ---------------------------------------------------------------- fp8 PLE on disk
class MemmapFp8Embedding(nn.Module):
    """Row-sharded fp8 e4m3 table read from safetensors files through numpy memmaps (host side)."""

    def __init__(self, shards: list[tuple[np.memmap, int]], rows_per_shard: int, dim: int, scale: float):
        super().__init__()
        self.shards = shards            # [(file memmap uint8, byte offset of the shard)]
        self.rows = rows_per_shard
        self.dim = dim
        self.scale = scale
        self.weight = torch.empty(0)    # transformers reads .weight.device to pick where to look up
        self.views = [np.ndarray((rows_per_shard, dim), dtype=np.uint8, buffer=mm, offset=off) for mm, off in shards]

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).cpu().numpy()
        shard = flat // self.rows
        local = flat % self.rows
        buf = np.empty((flat.shape[0], self.dim), dtype=np.uint8)
        for s in np.unique(shard):
            sel = shard == s
            buf[sel] = self.views[int(s)][local[sel]]
        t = torch.from_numpy(buf).view(torch.float8_e4m3fn).to(torch.bfloat16) * self.scale
        return t.view(*ids.shape, self.dim)


# ---------------------------------------------------------------- loading
def header(path: Path) -> dict:
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        return json.loads(fh.read(n)), 8 + n


def set_tensor(root: nn.Module, name: str, t: torch.Tensor):
    mod_name, _, leaf = name.rpartition(".")
    mod = root.get_submodule(mod_name) if mod_name else root
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(t, requires_grad=False)
    elif leaf in mod._buffers:
        mod._buffers[leaf] = t
    else:
        raise KeyError(name)


def build(model_dir: Path, device: torch.device, n_layers: int | None):
    from transformers import AutoConfig
    import transformers.models.qwen4_moe.modeling_qwen4_moe as m

    cfg = AutoConfig.from_pretrained(model_dir)
    tc = cfg.text_config
    full = tc.num_hidden_layers
    if n_layers and n_layers < full:
        for k, v in list(vars(tc).items()):
            if isinstance(v, list) and len(v) == full:
                setattr(tc, k, v[:n_layers])
        tc.num_hidden_layers = n_layers
        if getattr(tc, "ple_layer_ids", None):
            tc.ple_layer_ids = [i for i in tc.ple_layer_ids if i <= n_layers]  # 1-based: id k = layer k-1
    L = tc.num_hidden_layers

    install_routing_replay(m)
    with torch.device("meta"):
        model = m.Qwen4MoeTextModel(tc)
        lm_head = nn.Linear(tc.hidden_size, tc.vocab_size, bias=False)

    for layer in model.layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and isinstance(getattr(mlp, "experts", None), m.Qwen4MoeTextExperts):
            mlp.experts = Int4Experts(tc.num_experts, mlp.experts.act_fn)

    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    keep = {}
    for k, f in index.items():
        if not k.startswith(PREFIX):
            if k == "lm_head.weight":
                keep[k] = f
            continue
        rest = k[len(PREFIX):]
        if rest.startswith("layers."):
            if int(rest.split(".")[1]) >= L:
                continue
        keep[k] = f

    # PLE table: memmap, never loaded
    ple_shards = {k: f for k, f in keep.items() if ".ngram_embedding.shard_" in k}
    ple_scale_key = next((k for k in keep if k.endswith("ngram_embedding.weight_scale")), None)
    by_file: dict[str, list[str]] = {}
    for k, f in keep.items():
        if k in ple_shards:
            continue
        by_file.setdefault(f, []).append(k)

    experts: dict[tuple[int, str, str], dict[int, torch.Tensor]] = {}
    zero_vals = set()
    t0 = time.time()
    for f, names in sorted(by_file.items()):
        with safe_open(str(model_dir / f), framework="pt", device="cpu") as sf:
            for k in names:
                t = sf.get_tensor(k)
                if k == ple_scale_key:
                    continue
                if ".mlp.experts." in k:
                    parts = k[len(PREFIX):].split(".")      # layers.L.mlp.experts.E.proj.kind
                    li, e, proj, kind = int(parts[1]), int(parts[4]), parts[5], parts[6]
                    experts.setdefault((li, proj, kind), {})[e] = t
                    if kind == "qzeros" and len(zero_vals) < 4:
                        zero_vals.update(unpack_cols(t).unique().tolist())
                    continue
                name = "lm_head.weight" if k == "lm_head.weight" else k[len(PREFIX):]
                dt = torch.bfloat16 if t.is_floating_point() else t.dtype
                if name == "lm_head.weight":
                    lm_head._parameters["weight"] = nn.Parameter(t.to(device, dt), requires_grad=False)
                else:
                    set_tensor(model, name, t.to(device, dt))
    print(f"loaded dense tensors in {time.time() - t0:.0f} s; stored int4 zero values {sorted(zero_vals)}")
    if zero_vals != {7}:
        print("WARNING: expected stored zero 7 (GPTQ v1 sym); dequant offset may be wrong")

    for (li, proj, kind), d in experts.items():
        stacked = torch.stack([d[e] for e in range(len(d))]).to(device)
        ex = model.layers[li].mlp.experts
        short = proj.split("_")[0]  # gate / up / down
        suffix = {"qweight": "qw", "qzeros": "qz", "scales": "sc"}[kind]
        setattr(ex, f"{short}_{suffix}", stacked)

    if ple_shards:
        sf_scale = None
        with safe_open(str(model_dir / keep[ple_scale_key]), framework="pt", device="cpu") as sf:
            sf_scale = float(sf.get_tensor(ple_scale_key).item())
        mms, shards = {}, []
        order = sorted(ple_shards, key=lambda k: int(k.rsplit("shard_", 1)[1].split(".")[0]))
        rows = dim = None
        for k in order:
            f = ple_shards[k]
            if f not in mms:
                mms[f] = (np.memmap(model_dir / f, dtype=np.uint8, mode="r"), *header(model_dir / f))
            mm, hdr, base = mms[f]
            meta = hdr[k]
            assert meta["dtype"] == "F8_E4M3", meta
            rows, dim = meta["shape"]
            shards.append((mm, base + meta["data_offsets"][0]))
        emb_owner_name = order[0][len(PREFIX):].rsplit(".ngram_embedding.", 1)[0]
        owner = model.get_submodule(emb_owner_name)
        padded = owner.ngram_embedding.num_embeddings
        assert rows * len(shards) == padded, (rows, len(shards), padded)
        owner.ngram_embedding = MemmapFp8Embedding(shards, rows, dim, sf_scale)
        print(f"PLE: {len(shards)} fp8 shards x {rows} rows x {dim}, scale {sf_scale:g}, read from disk")

    # anything still on meta was not in the checkpoint: rebuild known init-time buffers, report the rest
    model.rotary_emb = m.Qwen4MoeTextRotaryEmbedding(config=tc).to(device)
    left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if left:
        print(f"STILL ON META ({len(left)}): {left[:20]}")
        raise SystemExit(2)
    return model.eval(), lm_head.eval(), tc


