"""Score projector checkpoints side by side on the SAME held-out clips, and build averaged checkpoints.

The eval inside train.py draws the next 24 batches of an endless stream each time, so two evals never see the
same clips and its headline number is token-weighted (long transcripts pull it down). That makes it too noisy
to pick a checkpoint with. This script:

  * builds a fresh eval stream with a fixed seed for every candidate, so all of them see identical clips;
  * gives every source the same weight, so each one gets about the same number of clips;
  * reports per-source loss and a "macro" score = the plain mean over sources (each source counts once),
    next to the token-weighted score train.py prints;
  * runs on both cards (torchrun) and adds the two cards' sums together.

Candidates are NAME=PATH, or NAME=PATH+PATH+... to average several checkpoints' projector weights
(a "checkpoint soup"); an averaged candidate is also written to --save-avg-dir so listen.py can load it.

  torchrun --nproc_per_node 2 compare_ckpts.py --batches 150 \
      final=/opt/b70/qwen4-ears/ckpt-mixed/ckpt-0020000.pt \
      avg4=/opt/b70/qwen4-ears/ckpt-mixed/ckpt-0018500.pt+...+ckpt-0020000.pt

  python compare_ckpts.py --average-only --save-avg-dir /tmp/x avg=a.pt+b.pt    # no model, just write the soup
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))


def average(paths: list[Path]) -> dict:
    """Mean of the projector weights; steps and sources recorded so the file says what it is."""
    acc, steps = None, []
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["projector"]
        steps.append(ck.get("step"))
        if acc is None:
            acc = {k: v.detach().double().clone() for k, v in sd.items()}
        else:
            if acc.keys() != sd.keys():
                raise ValueError(f"{p} has different projector keys")
            for k, v in sd.items():
                acc[k] += v.double()
    ref = torch.load(paths[0], map_location="cpu", weights_only=False)["projector"]
    out = {k: (v / len(paths)).to(ref[k].dtype) for k, v in acc.items()}
    return {"projector": out, "step": max(s for s in steps if s is not None) if any(steps) else None,
            "averaged_from": [str(p) for p in paths], "averaged_steps": steps}


def parse_candidates(specs: list[str]) -> list[tuple[str, list[Path]]]:
    out = []
    for s in specs:
        name, _, rhs = s.partition("=")
        if not rhs:
            raise SystemExit(f"candidate {s!r}: expected NAME=PATH[+PATH...]")
        paths = [Path(p) for p in rhs.split("+")]
        for p in paths:
            if not p.exists():
                raise SystemExit(f"candidate {name}: {p} not found")
        out.append((name, paths))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidates", nargs="+", help="NAME=PATH or NAME=PATH+PATH+... (averaged)")
    ap.add_argument("--model", type=Path, default=Path("/models/Qwen4-35B-A3B-W4A16-G128-FP8PLE"))
    ap.add_argument("--captioner", type=Path, default=Path("/opt/b70/qwen4-ears/encoder"))
    ap.add_argument("--shards", type=Path, default=Path("/data/shards"))
    ap.add_argument("--sources", default="", help="comma list; default: every source in the training mix of the "
                                                  "first candidate's checkpoint")
    ap.add_argument("--batches", type=int, default=150, help="eval batches per card")
    ap.add_argument("--token-budget", type=int, default=2600)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--save-avg-dir", type=Path, default=Path("/opt/b70/qwen4-ears/ckpt-keep"))
    ap.add_argument("--average-only", action="store_true", help="write the averaged candidates and stop")
    ap.add_argument("--json-out", type=Path, help="also write the results here")
    args = ap.parse_args()

    cands = parse_candidates(args.candidates)
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    log = (lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)) if rank == 0 else (lambda *a: None)

    # averaged candidates: written once (rank 0), loaded from disk by everyone
    resolved: list[tuple[str, Path]] = []
    for name, paths in cands:
        if len(paths) == 1:
            resolved.append((name, paths[0]))
            continue
        dst = args.save_avg_dir / f"avg-{name}.pt"
        if rank == 0:
            args.save_avg_dir.mkdir(parents=True, exist_ok=True)
            torch.save(average(paths), dst)
            log(f"wrote {dst} = mean of {len(paths)} checkpoints")
        resolved.append((name, dst))
    if args.average_only:
        return 0

    from train import (Projector, SampleStream, add_src, batches, build, collate, forward_loss, load_audio_encoder,
                       load_chat)

    if world > 1:
        dist.init_process_group("gloo", rank=rank, world_size=world)   # after rank 0 wrote the averages
        dist.barrier()
    dev = torch.device(f"xpu:{local}")
    torch.xpu.set_device(dev)

    if args.sources:
        sources = [s for s in args.sources.split(",") if s]
    else:
        ck0 = torch.load(resolved[0][1], map_location="cpu", weights_only=False)
        mix_spec = (ck0.get("args") or {}).get("mix")
        if not mix_spec:   # an average carries no args: take them from its first source checkpoint
            ck0 = torch.load(cands[0][1][0], map_location="cpu", weights_only=False)
            mix_spec = ck0["args"]["mix"]
        sources = [kv.split("=")[0] for kv in mix_spec.split(",") if kv and float(kv.split("=")[1]) > 0]
    mix = {s: 1.0 for s in sources}            # equal weight: every source gets about the same number of clips

    t0 = time.time()
    model, lm_head, tc = build(args.model, dev, None)
    model.eval()
    for p in list(model.parameters()) + list(lm_head.parameters()):
        p.requires_grad_(False)
    encoder = load_audio_encoder(args.captioner, dev)
    tok, _ = load_chat(args.model)
    pad_id = tok.convert_tokens_to_ids("<|endoftext|>") if "<|endoftext|>" in tok.get_vocab() else 0
    log(f"model loaded in {time.time() - t0:.0f} s; {len(resolved)} candidate(s); {len(sources)} sources; "
        f"{args.batches} batches x {world} card(s) each")

    results = {}
    for name, path in resolved:
        t1 = time.time()
        ck = torch.load(path, map_location="cpu", weights_only=False)
        projector = Projector(d_in=encoder.config.output_dim, d_out=tc.hidden_size)
        projector.load_state_dict(ck["projector"])
        projector.to(dev).eval()
        random.seed(args.seed * 10 + rank)     # batches() shuffles with the global RNG: same order every candidate
        ds = SampleStream(args.shards, mix, "eval", rank, world, args.seed, args.model, args.captioner,
                          args.max_tokens)
        dl = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=args.workers, prefetch_factor=4)
        it = batches(dl, args.token_budget)
        src, wsum, wtok = {}, 0.0, 0
        with torch.no_grad():
            for _ in range(args.batches):
                items = next(it)
                loss, ntok, ps = forward_loss(model, lm_head, encoder, projector, collate(items, dev, pad_id),
                                              [x[4] for x in items])
                add_src(src, ps)
                wsum += float(loss) * ntok; wtok += ntok
        del it, dl                              # stop this candidate's workers before the next one
        # add both cards together: per-source (loss sum, tokens) plus the token-weighted total
        keys = sorted(set(sources))
        vec = torch.tensor([v for k in keys for v in src.get(k, (0.0, 0))] + [wsum, wtok], dtype=torch.float64)
        if world > 1:
            dist.all_reduce(vec)
        per = {k: (float(vec[2 * i]), int(vec[2 * i + 1])) for i, k in enumerate(keys)}
        per_loss = {k: s / n for k, (s, n) in per.items() if n > 0}
        macro = sum(per_loss.values()) / max(1, len(per_loss))
        weighted = float(vec[-2]) / max(1.0, float(vec[-1]))
        results[name] = {"path": str(path), "step": ck.get("step"), "macro": macro, "token_weighted": weighted,
                         "per_source": per_loss, "tokens": {k: n for k, (_, n) in per.items()}}
        log(f"{name}: macro {macro:.4f}  token-weighted {weighted:.4f}  ({time.time() - t1:.0f} s) | "
            + " ".join(f"{k} {v:.3f}" for k, v in sorted(per_loss.items())))

    if rank == 0:
        names = list(results)
        log("summary (lower is better; macro = every source counted once):")
        for n in sorted(names, key=lambda n: results[n]["macro"]):
            r = results[n]
            log(f"  {n:<14} macro {r['macro']:.4f}  token-weighted {r['token_weighted']:.4f}  step {r['step']}")
        srcs = sorted({k for r in results.values() for k in r["per_source"]})
        log("per source, best candidate marked *:")
        for s in srcs:
            vals = {n: results[n]["per_source"].get(s) for n in names}
            best = min((v, n) for n, v in vals.items() if v is not None)[1]
            log(f"  {s:<18} " + "  ".join(f"{n} {v:.3f}{'*' if n == best else ' '}" for n, v in vals.items()
                                           if v is not None))
        if args.json_out:
            args.json_out.write_text(json.dumps(results, indent=2))
            log(f"wrote {args.json_out}")
    if world > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
