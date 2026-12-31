"""LoRA SFT of a small model on FinQA train (gold calculations), then merge for vLLM evaluation.

    python scripts/finqa_sft.py --model Qwen/Qwen3-1.7B --out runs/sft --merged-out /kaggle/working/model_sft

On GPUs without bf16 (T4) the weights stay in fp32 and matrix multiplies run in fp16 autocast with loss scaling;
training stops with a clear message if the loss stops being finite.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from finreason.finqa import load
from finreason.sft import batches, collate, encode

IGNORE = -100


def answer_loss(core, ids: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Summed next-token loss over answer tokens only.

    A full causal-LM loss scores every position against the 151k-word vocabulary: 6k tokens x 151k x 4 bytes
    is about 3.7 GB of logits, which ran a T4 out of memory. Only the ~40 answer tokens per example carry
    labels, so the vocabulary projection runs on those positions alone. Same loss value, a fraction of the memory.
    """
    h = core.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
    tgt = labels[:, 1:]
    keep = tgt != IGNORE
    logits = core.lm_head(h[keep]).float()
    return F.cross_entropy(logits, tgt[keep], reduction="sum"), int(keep.sum())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--out", type=Path, default=Path("runs/sft"))
    p.add_argument("--merged-out", type=Path, default=None)
    p.add_argument("--cache", default="data/finqa")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--batch-tokens", type=int, default=8192)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--seed", type=int, default=0, help="LoRA init and batch order")
    p.add_argument("--ckpt-every", type=int, default=50, help="optimizer steps between resumable checkpoints in OUT/ckpt")
    a = p.parse_args()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bf16 = dev == "cuda" and torch.cuda.is_bf16_supported() and "T4" not in torch.cuda.get_device_name()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if bf16 else torch.float32).to(dev)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    train = load("train", a.cache)
    train = train[: a.limit] if a.limit else train
    items = [r for r in (encode(tok, e, a.max_len) for e in train) if r]
    bs = batches(items, a.batch_tokens, seed=a.seed)
    steps = math.ceil(len(bs) * a.epochs / a.accum)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr, weight_decay=0.0)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda" and not bf16)
    amp = torch.bfloat16 if bf16 else torch.float16
    print(f"{len(items)} examples ({len(train) - len(items)} too long), {len(bs)} batches, {steps} optimizer steps, "
          f"{'bf16' if bf16 else 'fp32 weights + fp16 autocast'}", flush=True)
    model.train()
    log, t0, seen, bad, step = [], time.perf_counter(), 0, 0, 0
    order = (bs * math.ceil(a.epochs))[: steps * a.accum]
    core = model.get_base_model()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    splits, start = 0, 0
    ck = a.out / "ckpt"
    if (ck / "state.pt").exists():  # resume after a disconnect (Colab): same batch order, same optimizer state
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        st = torch.load(ck / "state.pt", weights_only=False)
        set_peft_model_state_dict(model, load_file(ck / "adapter" / "adapter_model.safetensors"))
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start, step, seen, bad, splits, log = st["i"], st["step"], 0, st["bad"], st["splits"], st["log"]
        torch.set_rng_state(st["rng"])
        if dev == "cuda" and st["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        print(f"resumed at optimizer step {step} of {steps}", flush=True)
    for i, b in enumerate(order):
        if i < start:
            continue
        n_ans = sum(sum(lab != IGNORE for lab in r["labels"][1:]) for r in b)
        parts, loss_sum, finite = [b], 0.0, True
        while parts:  # a batch that runs out of memory is split in half and retried, with the same total loss
            part = parts.pop()
            ids, labels, mask = (x.to(dev) for x in collate(part, pad))
            try:
                with torch.autocast(dev, dtype=amp, enabled=dev == "cuda"):
                    s_loss, _ = answer_loss(core, ids, mask, labels)
                loss = s_loss / n_ans / a.accum
                if not torch.isfinite(loss):
                    finite = False
                    break
                scaler.scale(loss).backward()
                loss_sum += s_loss.item()
                seen += int(mask.sum())
            except torch.OutOfMemoryError:
                del ids, labels, mask
                torch.cuda.empty_cache()
                if len(part) == 1:
                    raise
                splits += 1
                parts += [part[: len(part) // 2], part[len(part) // 2:]]
        loss = torch.tensor(loss_sum / n_ans)
        if not finite:
            bad += 1
            opt.zero_grad(set_to_none=True)
            if bad >= 10:
                raise SystemExit("loss is not finite 10 times: fp16 overflow; try a smaller learning rate or a bf16 GPU")
            continue
        if (i + 1) % a.accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % 20 == 0 or step in (1, steps):
                rec = {"step": step, "loss": loss.item(), "lr": sched.get_last_lr()[0],
                       "tokens_per_s": seen / (time.perf_counter() - t0)}
                log.append(rec)
                print(json.dumps(rec), flush=True)
            if a.ckpt_every and step % a.ckpt_every == 0 and step < steps:
                model.save_pretrained(ck / "adapter")
                torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(), "i": i + 1,
                            "step": step, "seen": seen, "bad": bad, "splits": splits, "log": log,
                            "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if dev == "cuda" else None}, ck / "state.tmp")
                (ck / "state.tmp").replace(ck / "state.pt")
    a.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.out / "adapter")
    meta = {"model": a.model, "seed": a.seed, "examples": len(items), "steps": step, "epochs": a.epochs, "lr": a.lr, "rank": a.rank,
            "precision": "bf16" if bf16 else "fp32+fp16 autocast", "nonfinite_batches": bad, "oom_splits": splits,
            "minutes": (time.perf_counter() - t0) / 60, "log": log}
    if dev == "cuda":
        meta["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    (a.out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    if ck.exists():
        import shutil
        shutil.rmtree(ck)  # finished: a later run must not resume from a stale checkpoint
    if a.merged_out:
        merged = model.merge_and_unload()
        merged.to(torch.float16).save_pretrained(a.merged_out, safe_serialization=True)
        tok.save_pretrained(a.merged_out)
        print("merged model saved to", a.merged_out)


if __name__ == "__main__":
    main()
