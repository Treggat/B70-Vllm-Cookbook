"""Train the audio projector: Qwen3-Omni audio encoder (frozen) -> projector (trained) -> Qwen 4 (frozen).

Data: WebDataset shards from pack_shards.py (<key>.flac 16 kHz mono + <key>.json with prompt/target),
mixed by per-source weights into one shuffled stream. Each sample becomes a Qwen 4 chat turn rendered by
Qwen 4's own encoding_qwen4.py (thinking off):

  user:      <|audio_start|><|audio_pad|> x N<|audio_end|>{prompt}
  assistant: {target}            <- the only tokens with loss

Two cards = two processes (torchrun --nproc_per_node 2): each holds a full Qwen 4 + encoder + projector and
reads its own share of the shards; projector gradients are averaged over gloo (CPU) every step.

  torchrun --nproc_per_node 2 train.py --mix clotho=1 --steps 2000
  ONEAPI_DEVICE_SELECTOR=level_zero:1 python train.py --mix clotho=1 --steps 20   # one card, smoke test
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import io
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q4model import AUDIO_PAD, build, route_contexts  # noqa: E402

IGNORE = -100


# ---------------------------------------------------------------- audio encoder + projector
def load_audio_encoder(captioner_dir: Path, device):
    """The Captioner's thinker.audio_tower (Qwen3-Omni AuT), frozen, bf16."""
    from safetensors import safe_open
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

    cfg = json.loads((captioner_dir / "config.json").read_text())["thinker_config"]["audio_config"]
    enc_cfg = Qwen3OmniMoeAudioEncoderConfig(**{k: v for k, v in cfg.items() if k != "model_type"})
    with torch.device("meta"):
        enc = Qwen3OmniMoeAudioEncoder(enc_cfg)
    index = json.loads((captioner_dir / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "thinker.audio_tower."
    state = {}
    for f in sorted({f for k, f in index.items() if k.startswith(prefix)}):
        with safe_open(str(captioner_dir / f), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k.startswith(prefix):
                    state[k[len(prefix):]] = sf.get_tensor(k).to(torch.bfloat16)
    missing, unexpected = enc.load_state_dict(state, strict=False, assign=True)
    # the sinusoid position table is computed at init, not stored: rebuild it off the meta device
    enc.positional_embedding = type(enc.positional_embedding)(enc_cfg.max_source_positions, enc_cfg.d_model)
    left = [n for n, t in list(enc.named_parameters()) + list(enc.named_buffers()) if t.is_meta]
    if left or unexpected:
        raise RuntimeError(f"audio encoder load: still meta {left[:8]}, unexpected {unexpected[:8]}")
    enc = enc.to(device).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


def encoder_output_lengths(mel_frames: torch.Tensor, n_window: int = 50) -> torch.Tensor:
    chunk = n_window * 2
    leave = mel_frames % chunk
    feat = (leave - 1) // 2 + 1
    return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (mel_frames // chunk) * 13


class Projector(nn.Module):
    def __init__(self, d_in: int = 2048, d_hidden: int = 4096, d_out: int = 2048):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        nn.init.normal_(self.fc2.weight, std=0.02 / math.sqrt(2))
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(self.norm(x.float()))))


# ---------------------------------------------------------------- text side
def load_chat(model_dir: Path):
    """Qwen 4's own tokenizer + chat encoder (trust_remote_code files in the model folder)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    spec = importlib.util.spec_from_file_location("encoding_qwen4", model_dir / "encoding_qwen4.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod
    spec.loader.exec_module(mod)
    return tok, mod.Qwen4ChatEncoder(tok)


def render(chat, prompt: str, target: str, n_audio: int):
    msgs = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt}]},
            {"role": "assistant", "content": target}]
    ids, labels = chat.render_tokens_and_labels(msgs, enable_thinking=False)
    i = ids.index(AUDIO_PAD)
    ids = ids[:i] + [AUDIO_PAD] * n_audio + ids[i + 1:]
    labels = labels[:i] + [IGNORE] * n_audio + labels[i + 1:]
    return ids, labels


# ---------------------------------------------------------------- data
def parse_mix(spec: str) -> dict[str, float]:
    out = {}
    for part in spec.split(","):
        name, _, w = part.partition("=")
        out[name.strip()] = float(w or 1)
    return out


class SampleStream(torch.utils.data.IterableDataset):
    """Endless weighted mix of sources; each item = (mel [128, frames] float16, ids, labels, n_audio)."""

    def __init__(self, shard_root: Path, mix: dict[str, float], split: str, rank: int, world: int, seed: int,
                 model_dir: Path, captioner_dir: Path, max_tokens: int):
        self.shard_root, self.mix, self.split = shard_root, mix, split
        self.rank, self.world, self.seed = rank, world, seed
        self.model_dir, self.captioner_dir, self.max_tokens = model_dir, captioner_dir, max_tokens

    def _urls(self, source):
        if not (self.shard_root / source / "_done").exists():
            raise FileNotFoundError(f"{source} is not fully packed yet (no _done marker): its last shard may be "
                                    "half written")
        urls = sorted(glob.glob(str(self.shard_root / source / self.split / "*.tar")))
        if not urls and self.split != "train":  # a small set can have no held-out files:
            return []                             # leave it out of the eval instead of stopping the run
        if not urls:
            raise FileNotFoundError(f"no shards for {source}/{self.split} under {self.shard_root}")
        return urls

    def __iter__(self):
        import soundfile as sf
        import webdataset as wds
        from transformers import WhisperFeatureExtractor

        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = random.Random(self.seed * 1000 + self.rank * 100 + wid)
        fe = WhisperFeatureExtractor.from_pretrained(self.captioner_dir)
        _, chat = load_chat(self.model_dir)
        streams, weights = [], []
        for source, w in self.mix.items():
            urls = self._urls(source)
            if not urls:
                continue
            mine = urls[(self.rank * nw + wid) % len(urls)::] if len(urls) < self.world * nw else urls[self.rank * nw + wid::self.world * nw]
            # train.py already gives each rank/worker its shards: WebDataset's own splitters would split again
            # (an empty stream for some workers) and single_node_only raises when world > 1
            def endless(urls=mine):
                epoch = 0
                while True:                      # WebDataset's repeat=True still ended after one pass
                    order = list(urls)
                    random.Random(self.seed + epoch).shuffle(order)
                    ds = wds.WebDataset(order, shardshuffle=False, empty_check=False,
                                        nodesplitter=None, workersplitter=None)
                    if self.split == "train":
                        ds = ds.shuffle(500, rng=rng)
                    yield from ds
                    epoch += 1

            streams.append(endless())
            weights.append(w)
        while True:
            s = rng.choices(range(len(streams)), weights)[0]
            sample = next(streams[s])
            meta = json.loads(sample["json"])
            wav, sr = sf.read(io.BytesIO(sample["flac"]), dtype="float32")
            feats = fe(wav, sampling_rate=16000, return_tensors="np", padding="do_not_pad", truncation=False)
            mel = feats["input_features"][0]                       # [128, frames]
            n_audio = int(encoder_output_lengths(torch.tensor(mel.shape[1])))
            target = meta["target"]
            if meta["source"] == "clotho":  # one caption per sample: random in training, the first in eval
                caps = clotho_captions(target)
                if len(caps) != 5:  # ~5% of clips do not split cleanly (a piece could hold two captions): drop them
                    continue
                target = rng.choice(caps) if self.split == "train" else caps[0]
            ids, labels = render(chat, meta["prompt"], target, n_audio)
            if len(ids) > self.max_tokens:
                continue
            yield torch.from_numpy(mel.astype(np.float16)), ids, labels, n_audio, meta["source"]


def clotho_captions(text: str) -> list[str]:
    """Clotho packs a clip's 5 captions as one string, some without a final period ("...on the track Race cars
    passing..."). Trained on as one target, the model learned to always answer with five captions."""
    parts = [p for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p]
    if len(parts) < 5:  # a caption missing its period: also cut at "lowercase word, space, Capitalised word"
        finer = [p for x in parts for p in re.split(r"(?<=[a-z0-9])\s+(?=[A-Z][a-z ])", x) if p]
        if len(finer) == 5:
            parts = finer
    return [p if p[-1] in ".!?" else p + "." for p in parts]


def batches(loader, token_budget: int, pool_size: int = 64):
    """Group similar lengths: fill a pool, sort by length, cut batches whose padded size fits the budget."""
    pool = []
    for item in loader:
        pool.append(item)
        if len(pool) < pool_size:
            continue
        pool.sort(key=lambda x: len(x[1]))
        out, cur = [], []
        for it in pool:
            if cur and (len(cur) + 1) * len(it[1]) > token_budget:
                out.append(cur); cur = []
            cur.append(it)
        pool = cur          # leftovers wait for the next pool
        random.shuffle(out)
        yield from out


def collate(items, device, pad_id: int):
    L = max(len(it[1]) for it in items)
    ids = torch.full((len(items), L), pad_id, dtype=torch.long)
    labels = torch.full((len(items), L), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(items), L), dtype=torch.long)
    for i, it in enumerate(items):
        n = len(it[1])
        ids[i, :n] = torch.tensor(it[1]); labels[i, :n] = torch.tensor(it[2]); mask[i, :n] = 1
    mels = torch.cat([it[0] for it in items], dim=1)              # packed along time for the encoder
    mel_lens = torch.tensor([it[0].shape[1] for it in items])
    return ids.to(device), labels.to(device), mask.to(device), mels.to(device), mel_lens.to(device)


# ---------------------------------------------------------------- step
def forward_loss(model, lm_head, encoder, projector, batch, sources=None):
    """Mean loss over all target tokens; with `sources` (one name per row) also {source: (loss sum, tokens)}.
    The mean is token-weighted, so long transcripts dominate it: the per-source sums show each task's trend."""
    ids, labels, mask, mels, mel_lens = batch
    with torch.no_grad():
        audio = encoder(input_features=mels.to(torch.bfloat16), feature_lens=mel_lens).last_hidden_state
    audio = projector(audio).to(torch.bfloat16)
    emb = model.embed_tokens(ids)
    pad_mask = (ids == AUDIO_PAD).unsqueeze(-1)
    if int(pad_mask.sum()) != audio.shape[0]:
        raise RuntimeError(f"audio tokens {audio.shape[0]} != placeholders {int(pad_mask.sum())}")
    emb = emb.masked_scatter(pad_mask, audio)
    out = model(inputs_embeds=emb, ple_input_ids=ids, attention_mask=mask, use_cache=False)
    h = out.last_hidden_state[:, :-1]
    tgt = labels[:, 1:]
    sel = tgt != IGNORE
    logits = lm_head(h[sel])
    tok_loss = F.cross_entropy(logits.float(), tgt[sel], reduction="none")
    per_src = {}
    if sources is not None:
        rows = sel.nonzero()[:, 0]
        with torch.no_grad():
            for r, src in enumerate(sources):
                m = rows == r
                s, n = float(tok_loss[m].sum()), int(m.sum())
                a, b = per_src.get(src, (0.0, 0))
                per_src[src] = (a + s, b + n)
    return tok_loss.mean(), int(sel.sum()), per_src


def fmt_src(per_src):
    return " ".join(f"{k} {v[0] / max(1, v[1]):.3f}" for k, v in sorted(per_src.items()))


def add_src(acc, per_src):
    for k, (a, b) in per_src.items():
        x, y = acc.get(k, (0.0, 0))
        acc[k] = (x + a, y + b)


def allreduce_grads(params, world):
    if world == 1:
        return
    flat = torch.cat([p.grad.reshape(-1) for p in params]).float().cpu()
    dist.all_reduce(flat)
    flat /= world
    off = 0
    for p in params:
        n = p.grad.numel()
        p.grad.copy_(flat[off:off + n].view_as(p.grad).to(p.grad.device))
        off += n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=Path("/models/Qwen4-35B-A3B-W4A16-G128-FP8PLE"))
    ap.add_argument("--captioner", type=Path, default=Path("/data/models/Qwen3-Omni-30B-A3B-Captioner"))
    ap.add_argument("--shards", type=Path, default=Path("/data/shards"))
    ap.add_argument("--mix", default="clotho=1", help="source=weight,...")
    ap.add_argument("--out", type=Path, default=Path("/opt/b70/qwen4-ears/ckpt"))
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--token-budget", type=int, default=2600, help="padded tokens per step per card")
    ap.add_argument("--max-tokens", type=int, default=1024, help="drop samples longer than this")
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--mem-fraction", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--init", type=Path, help="start the projector from this checkpoint's weights (fresh optimizer)")
    args = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if world > 1:
        dist.init_process_group("gloo", rank=rank, world_size=world)
    dev = torch.device(f"xpu:{local}")
    torch.xpu.set_device(dev)
    torch.xpu.set_per_process_memory_fraction(args.mem_fraction, dev)
    torch.manual_seed(args.seed)
    log = (lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)) if rank == 0 else (lambda *a: None)

    t0 = time.time()
    model, lm_head, tc = build(args.model, dev, None)
    for p in list(model.parameters()) + list(lm_head.parameters()):
        p.requires_grad_(False)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False, "context_fn": route_contexts})
    encoder = load_audio_encoder(args.captioner, dev)
    projector = Projector(d_in=encoder.config.output_dim, d_out=tc.hidden_size).to(dev)
    params = [p for p in projector.parameters()]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, args.steps)))))
    step = 0
    args.out.mkdir(parents=True, exist_ok=True)
    latest = args.out / "latest.pt"
    if args.init and not latest.exists():
        projector.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=False)["projector"])
        log(f"projector initialised from {args.init}")
    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        projector.load_state_dict(ck["projector"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step = ck["step"]
        log(f"resumed from step {step}")
    log(f"loaded in {time.time() - t0:.0f} s; projector {sum(p.numel() for p in params) / 1e6:.1f} M params; world {world}")

    mix = parse_mix(args.mix)
    tok, _ = load_chat(args.model)
    pad_id = tok.convert_tokens_to_ids("<|endoftext|>") if "<|endoftext|>" in tok.get_vocab() else 0

    def loader(split, seed):
        ds = SampleStream(args.shards, mix, split, rank, world, seed, args.model, args.captioner, args.max_tokens)
        return torch.utils.data.DataLoader(ds, batch_size=None, num_workers=args.workers, prefetch_factor=4,
                                           persistent_workers=True)

    train_batches = batches(loader("train", args.seed + step), args.token_budget)
    eval_batches = None                      # made on first use, then reused (its workers stay up)
    agg = {"loss": 0.0, "tok": 0, "clips": 0, "n": 0}
    src_agg = {}
    tick = time.time()
    while step < args.steps:
        items = next(train_batches)
        batch = collate(items, dev, pad_id)
        loss, ntok, per_src = forward_loss(model, lm_head, encoder, projector, batch, [it[4] for it in items])
        add_src(src_agg, per_src)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        allreduce_grads(params, world)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step(); sched.step(); step += 1
        agg["loss"] += float(loss); agg["tok"] += ntok; agg["clips"] += len(items); agg["n"] += 1
        if step % args.log_every == 0:
            dt = time.time() - tick
            log(f"step {step} loss {agg['loss'] / agg['n']:.4f} lr {sched.get_last_lr()[0]:.2e} gnorm {gnorm:.2f} "
                f"clips/s {agg['clips'] * world / dt:.2f} (x{world} cards) target tok/s {agg['tok'] * world / dt:.0f} "
                f"mem {torch.xpu.max_memory_allocated(dev) / 2**30:.1f} GiB")
            log(f"  per source (rank 0): {fmt_src(src_agg)}")
            agg = {"loss": 0.0, "tok": 0, "clips": 0, "n": 0}
            src_agg = {}
            tick = time.time()
        if step % args.save_every == 0 and rank == 0:
            ck = {"projector": projector.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                  "step": step, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
            torch.save(ck, args.out / f"ckpt-{step:07d}.pt")
            torch.save(ck, latest)
            for old in sorted(args.out.glob("ckpt-*.pt"))[:-2]:   # house rule: 3 copies at most (2 + latest.pt)
                old.unlink()
            log(f"saved step {step}")
        if step % args.eval_every == 0:
            if eval_batches is None:
                eval_batches = batches(loader("eval", 7), args.token_budget)
            ev = eval_batches
            tot, n, ev_src = 0.0, 0, {}
            with torch.no_grad():
                model.eval()
                for _ in range(args.eval_batches):
                    ev_items = next(ev)
                    l, _, ps = forward_loss(model, lm_head, encoder, projector, collate(ev_items, dev, pad_id),
                                            [it[4] for it in ev_items])
                    tot += float(l); n += 1
                    add_src(ev_src, ps)
                model.train()
            log(f"eval step {step} loss {tot / max(1, n):.4f} | per source: {fmt_src(ev_src)}")
    log("done")
    if world > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
