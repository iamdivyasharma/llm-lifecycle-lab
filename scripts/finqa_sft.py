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

from finreason.finqa import load
from finreason.sft import batches, collate, encode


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
    p.add_argument("--batch-tokens", type=int, default=6144)
    p.add_argument("--accum", type=int, default=2)
    a = p.parse_args()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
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
    bs = batches(items, a.batch_tokens)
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
    for i, b in enumerate(order):
        ids, labels, mask = (x.to(dev) for x in collate(b, tok.pad_token_id or tok.eos_token_id))
        with torch.autocast(dev, dtype=amp, enabled=dev == "cuda"):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss / a.accum
        if not torch.isfinite(loss):
            bad += 1
            opt.zero_grad(set_to_none=True)
            if bad >= 10:
                raise SystemExit("loss is not finite 10 times: fp16 overflow; try a smaller learning rate or a bf16 GPU")
            continue
        scaler.scale(loss).backward()
        seen += int(mask.sum())
        if (i + 1) % a.accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % 20 == 0 or step in (1, steps):
                rec = {"step": step, "loss": loss.item() * a.accum, "lr": sched.get_last_lr()[0],
                       "tokens_per_s": seen / (time.perf_counter() - t0)}
                log.append(rec)
                print(json.dumps(rec), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.out / "adapter")
    meta = {"model": a.model, "examples": len(items), "steps": step, "epochs": a.epochs, "lr": a.lr, "rank": a.rank,
            "precision": "bf16" if bf16 else "fp32+fp16 autocast", "nonfinite_batches": bad,
            "minutes": (time.perf_counter() - t0) / 60, "log": log}
    if dev == "cuda":
        meta["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    (a.out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    if a.merged_out:
        merged = model.merge_and_unload()
        merged.to(torch.float16).save_pretrained(a.merged_out, safe_serialization=True)
        tok.save_pretrained(a.merged_out)
        print("merged model saved to", a.merged_out)


if __name__ == "__main__":
    main()
