"""Stage 3: pre-train a small GPT from scratch on the curated corpus.

    python scripts/pretrain.py --size M --tokens 60_000_000 --data data/pretrain --out results/pretrain_M.json
Mixed precision (fp16 on a T4), AdamW, linear warmup then cosine decay, gradient clipping. Logs
validation loss at regular intervals so the scaling study can use the whole curve.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from lifecycle.model import GPT, SIZES


def batches(path: Path, seq: int, bs: int, device, seed: int):
    data = np.memmap(path, dtype=np.uint16, mode="r")
    g = np.random.default_rng(seed)
    while True:
        ix = g.integers(0, len(data) - seq - 1, bs)
        x = torch.from_numpy(np.stack([data[i:i + seq] for i in ix]).astype(np.int64))
        y = torch.from_numpy(np.stack([data[i + 1:i + 1 + seq] for i in ix]).astype(np.int64))
        yield x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def val_loss(model, path: Path, seq: int, bs: int, device, steps: int = 40) -> float:
    model.eval()
    it, losses = batches(path, seq, bs, device, seed=1234), []
    for _ in range(steps):
        x, y = next(it)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            losses.append(model(x, y)[1].item())
    model.train()
    return float(np.mean(losses))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--size", choices=list(SIZES), default="M")
    p.add_argument("--tokens", type=float, default=60e6)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=None, help="default scales with size: 1e-3 (S), 8e-4 (M), 6e-4 (L)")
    p.add_argument("--evals", type=int, default=15)
    p.add_argument("--data", type=Path, default=Path("data/pretrain"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save", type=Path, default=None)
    a = p.parse_args()

    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SIZES[a.size]
    model = GPT(cfg).to(dev)
    n = cfg.non_embedding_params()
    lr = a.lr or {"S": 1e-3, "M": 8e-4, "L": 6e-4}[a.size]
    decay = [p_ for n_, p_ in model.named_parameters() if p_.dim() >= 2]
    no_decay = [p_ for n_, p_ in model.named_parameters() if p_.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), fused=dev.type == "cuda")
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    tok_per_step = a.batch * cfg.seq_len
    steps = int(a.tokens // tok_per_step)
    warm = max(1, steps // 50)
    every = max(1, steps // a.evals)
    it = batches(a.data / "train.bin", cfg.seq_len, a.batch, dev, seed=0)
    log, t0 = [], time.perf_counter()
    print(f"size {a.size}: {n / 1e6:.1f}M non-embedding params, {steps} steps of {tok_per_step:,} tokens")
    for s in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr * (s / warm if s <= warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
        x, y = next(it)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if s % every == 0 or s == steps:
            v = val_loss(model, a.data / "val.bin", cfg.seq_len, a.batch, dev)
            tokens = s * tok_per_step
            el = time.perf_counter() - t0
            log.append({"step": s, "tokens": tokens, "flops": 6.0 * n * tokens, "train_loss": loss.item(), "val_loss": v,
                        "minutes": el / 60, "tokens_per_s": tokens / el})
            print(f"step {s}/{steps} train {loss.item():.3f} val {v:.3f} ({tokens / el:,.0f} tok/s)", flush=True)
    out = {"size": a.size, "non_embedding_params": n, "config": cfg.__dict__, "lr": lr, "tokens": steps * tok_per_step,
           "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else None, "log": log}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if a.save:
        a.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": cfg.__dict__, "state_dict": model.state_dict()}, a.save)


if __name__ == "__main__":
    main()
