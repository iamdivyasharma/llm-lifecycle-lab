"""GRPO on FinQA, starting from the SFT model: vLLM samples, the verifier scores, a LoRA on top of the SFT weights learns.

    python scripts/finqa_grpo.py --model /path/to/model_sft --out runs/grpo --merged-out /path/to/model_grpo

Every step, on one GPU:
1. vLLM samples --group completions for each of --prompts training questions (yes/no questions excluded: a policy
   can farm them by always answering yes), using the latest LoRA adapter.
2. The verifier scores them (finreason.grpo.reward) and rewards are centred inside each question's group.
3. The policy-gradient loss is backpropagated through the LoRA only; one optimizer step; the adapter is saved and
   handed to vLLM for the next step.
Every --eval-every steps the current policy answers --dev dev questions greedily; the best step by dev accuracy
(answer taken from the executed program) is kept, so the test set is never used for any choice.
Logs: steps.jsonl (reward, learning signal, loss, gradient norm, KL, timings), grads.jsonl (where gradients land),
dev.jsonl (dev accuracy curve), train_meta.json (settings, GPU, minutes). Resumable after a disconnect.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch

from finreason.finqa import load
from finreason.grpo import grad_groups, group_advantages, pg_loss, prompt_ids, reward, token_logprobs, training_items
from finreason.sft import batches, collate


class VLLMSampler:
    """vLLM in the same process, given a fraction of the GPU; LoRA adapters are hot-swapped by id each step."""

    def __init__(self, model: str, a, dtype: str):
        from vllm import LLM

        self.llm = LLM(model=model, dtype=dtype, enable_lora=True, max_lora_rank=max(16, a.rank), max_loras=1,
                       gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_model_len, seed=a.seed,
                       enable_prefix_caching=True)

    def generate(self, prompts, n, temperature, max_tokens, adapter, seed):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        sp = SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=max_tokens, seed=seed)
        lora = LoRARequest(f"a{adapter[0]}", adapter[0], str(adapter[1])) if adapter else None
        outs = self.llm.generate([{"prompt_token_ids": p} for p in prompts], sp, lora_request=lora, use_tqdm=False)
        return [[(list(c.token_ids), c.text, c.finish_reason == "length") for c in o.outputs] for o in outs]


class HFSampler:
    """Plain transformers generation with the policy itself: for CPU tests only (slow)."""

    def __init__(self, model, tok):
        self.model, self.tok = model, tok

    @torch.no_grad()
    def generate(self, prompts, n, temperature, max_tokens, adapter, seed):
        torch.manual_seed(seed)
        self.model.eval()
        out = []
        for p in prompts:
            ids = torch.tensor([p] * n)
            kw = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
            g = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_tokens,
                                    pad_token_id=self.tok.eos_token_id, eos_token_id=self.tok.eos_token_id, **kw)[:, len(p):]
            row = []
            for s in g.tolist():
                if self.tok.eos_token_id in s:
                    s, cut = s[: s.index(self.tok.eos_token_id) + 1], False
                else:
                    cut = True
                row.append((s, self.tok.decode(s, skip_special_tokens=True), cut))
            out.append(row)
        self.model.train()
        return out


def evaluate_dev(sampler, dev, dev_prompts, adapter, a) -> dict:
    outs = sampler.generate(dev_prompts, 1, 0.0, a.max_tokens, adapter, a.seed)
    strict = executed = 0
    for e, o in zip(dev, outs, strict=True):
        _, s = reward(e, o[0][1])
        strict += s["reward"] == 1.0
        executed += bool(s["correct_executed"])
    return {"dev_accuracy": strict / len(dev), "dev_accuracy_executed": executed / len(dev)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="the merged SFT model")
    p.add_argument("--out", type=Path, default=Path("runs/grpo"))
    p.add_argument("--merged-out", type=Path, default=None)
    p.add_argument("--cache", default="data/finqa")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--prompts", type=int, default=32, help="questions per step")
    p.add_argument("--group", type=int, default=8, help="samples per question")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--max-model-len", type=int, default=3072)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--beta", type=float, default=0.0, help="KL penalty to the SFT model (0: measured, not penalised)")
    p.add_argument("--kl-every", type=int, default=10, help="steps between KL and gradient-location measurements")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--dev", type=int, default=300)
    p.add_argument("--batch-tokens", type=int, default=16384)
    p.add_argument("--gpu-mem", type=float, default=0.35, help="share of the GPU for vLLM; training gets the rest")
    p.add_argument("--max-minutes", type=float, default=0, help="stop cleanly after this long (0: no limit)")
    p.add_argument("--limit", type=int, default=0, help="training questions (smoke tests)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sampler", choices=["vllm", "hf"], default="vllm")
    a = p.parse_args()
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev_ = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name() if dev_ == "cuda" else "cpu"
    bf16 = dev_ == "cuda" and torch.cuda.is_bf16_supported() and "T4" not in gpu
    a.out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)

    room = a.max_model_len - a.max_tokens
    train = [e for e in load("train", a.cache) if not isinstance(e.answer, str)]
    train = [(e, ids) for e in train if len(ids := prompt_ids(tok, e)) <= room]
    train = train[: a.limit] if a.limit else train
    dev = [(e, ids) for e in load("dev", a.cache) if len(ids := prompt_ids(tok, e)) <= room][: a.dev]
    dev_ex, dev_prompts = [e for e, _ in dev], [i for _, i in dev]

    sampler = VLLMSampler(a.model, a, "bfloat16" if bf16 else "float16") if a.sampler == "vllm" else None
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if bf16 else torch.float32).to(dev_)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    model.train()  # gradient checkpointing only runs in train mode; LoRA dropout is 0, so outputs are unchanged
    core = model.get_base_model()
    if sampler is None:
        sampler = HFSampler(model, tok)
    lora_params = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
    opt = torch.optim.AdamW([q for _, q in lora_params], lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    warm = 5
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    scaler = torch.amp.GradScaler(enabled=dev_ == "cuda" and not bf16)
    amp = torch.bfloat16 if bf16 else torch.float16
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    order = list(range(len(train)))
    rng = random.Random(a.seed)
    rng.shuffle(order)
    ck, cur = a.out / "ckpt", a.out / "adapter_current"
    start, best, dev_log, minutes_before = 0, None, [], 0.0
    if (ck / "state.pt").exists():
        st = torch.load(ck / "state.pt", weights_only=False)
        set_peft_model_state_dict(model, load_file(ck / "adapter" / "adapter_model.safetensors"))
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start, best, dev_log, order, minutes_before = st["step"], st["best"], st["dev_log"], st["order"], st["minutes"]
        torch.set_rng_state(st["rng"])
        model.save_pretrained(cur)  # the sampler must start from the checkpoint, not from later unsaved steps
        print(f"resumed at step {start}", flush=True)
    for name in ("steps.jsonl", "grads.jsonl"):  # logs must match the restored state: drop steps after the checkpoint
        f = a.out / name
        if f.exists():
            keep = [ln for ln in f.read_text().splitlines() if ln and json.loads(ln)["step"] <= start]
            f.write_text("".join(ln + "\n" for ln in keep))
    (a.out / "dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in dev_log))
    print(f"{len(train)} training questions, {len(dev)} dev questions, GPU {gpu}, {'bf16' if bf16 else 'fp16 autocast'}", flush=True)

    def adapter_for(step: int):
        return (step + 1, cur) if (cur / "adapter_config.json").exists() and step > 0 else None

    def log_dev(step: int, adapter) -> None:
        nonlocal best
        t = time.perf_counter()
        r = evaluate_dev(sampler, dev_ex, dev_prompts, adapter, a) | {"step": step, "seconds": time.perf_counter() - t}
        dev_log.append(r)
        with open(a.out / "dev.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        print("dev", json.dumps(r), flush=True)
        if best is None or r["dev_accuracy_executed"] > best["dev_accuracy_executed"]:
            best = r
            if adapter:
                shutil.copytree(cur, a.out / "adapter_best", dirs_exist_ok=True)

    t_run = time.perf_counter()
    if start == 0:
        log_dev(0, None)  # step 0 is the SFT model itself: the baseline the RL run has to beat
    step = start
    for step in range(start, a.steps):
        if a.max_minutes and minutes_before + (time.perf_counter() - t_run) / 60 > a.max_minutes:
            print(f"time limit reached at step {step}", flush=True)
            break
        t0 = time.perf_counter()
        k = step * a.prompts
        idx = [order[(k + j) % len(order)] for j in range(a.prompts)]
        exs, prompts = [train[i][0] for i in idx], [train[i][1] for i in idx]
        outs = sampler.generate(prompts, a.group, a.temperature, a.max_tokens, adapter_for(step), a.seed + step)
        rewards, comps, flat_prompts, strict, cut = [], [], [], 0, 0
        for e, pr, o in zip(exs, prompts, outs, strict=True):
            for ids, text, truncated in o:
                r, s = reward(e, text)
                rewards.append(r)
                comps.append(ids)
                flat_prompts.append(pr)
                strict += s["reward"] == 1.0
                cut += truncated
        adv = group_advantages(rewards, a.group)
        items = training_items(flat_prompts, comps, adv)
        informative = sum(any(adv[i + j] != 0 for j in range(a.group)) for i in range(0, len(adv), a.group))
        t_gen = time.perf_counter() - t0

        t1 = time.perf_counter()
        measure = step % a.kl_every == 0
        n_tok = sum(len(it["labels"]) - it["labels"].count(-100) for it in items)
        loss_sum, nll_sum, kl_sum, gnorm, groups = 0.0, 0.0, 0.0, None, None
        if items:
            for mb in batches(items, a.batch_tokens, seed=step):
                ids, labels, mask = (x.to(dev_) for x in collate(mb, pad))
                adv_t = torch.tensor([it["adv"] for it in mb], device=dev_, dtype=torch.float32)
                with torch.autocast(dev_, dtype=amp, enabled=dev_ == "cuda"):
                    logp, rows = token_logprobs(core, ids, mask, labels)
                    ref = None
                    if measure or a.beta:
                        with torch.no_grad(), model.disable_adapter():
                            ref, _ = token_logprobs(core, ids, mask, labels)
                    loss, kl = pg_loss(logp, rows, adv_t, ref, a.beta)
                scaler.scale(loss / n_tok).backward()
                loss_sum += loss.item()
                nll_sum += -logp.detach().sum().item()
                if kl is not None:
                    kl_sum += kl.detach().sum().item()
            scaler.unscale_(opt)
            if measure:
                groups = grad_groups(lora_params)
            gnorm = float(torch.nn.utils.clip_grad_norm_([q for _, q in lora_params], 1.0))
            if math.isfinite(gnorm):
                scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            model.save_pretrained(cur)  # the next step samples from the updated policy
        t_train = time.perf_counter() - t1

        n = len(rewards)
        rec = {"step": step + 1, "reward": sum(rewards) / n, "strict_correct": strict / n,
               "executed_correct": sum(r > 0 for r in rewards) / n, "learning_signal": informative / len(exs),
               "trained_samples": len(items), "completion_tokens": sum(map(len, comps)) / n, "truncated": cut / n,
               "loss": loss_sum / n_tok if n_tok else None, "nll_per_token": nll_sum / n_tok if n_tok else None,
               "kl_per_token": kl_sum / n_tok if (measure and n_tok) else None, "grad_norm": gnorm,
               "lr": sched.get_last_lr()[0], "seconds_sampling": t_gen, "seconds_training": t_train}
        with open(a.out / "steps.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if groups:
            with open(a.out / "grads.jsonl", "a") as f:
                f.write(json.dumps({"step": step + 1, **groups}) + "\n")
        print(json.dumps({k_: round(v, 4) if isinstance(v, float) else v for k_, v in rec.items()}), flush=True)

        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            log_dev(step + 1, (step + 2, cur) if items or (cur / "adapter_config.json").exists() else None)
        if (step + 1) % a.eval_every == 0 and step + 1 < a.steps:
            model.save_pretrained(ck / "adapter")
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                        "step": step + 1, "best": best, "dev_log": dev_log, "order": order, "rng": torch.get_rng_state(),
                        "minutes": minutes_before + (time.perf_counter() - t_run) / 60}, ck / "state.tmp")
            (ck / "state.tmp").replace(ck / "state.pt")
        step += 1

    minutes = minutes_before + (time.perf_counter() - t_run) / 60
    meta = {"model": a.model, "steps_done": step, "settings": {k_: str(v) for k_, v in vars(a).items()},
            "training_questions": len(train), "gpu": gpu, "precision": "bf16" if bf16 else "fp16 autocast",
            "minutes": minutes, "best": best, "dev_curve": dev_log}
    if dev_ == "cuda":
        meta["peak_training_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    (a.out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    if ck.exists():
        shutil.rmtree(ck)
    print("best dev step:", json.dumps(best), flush=True)

    if a.merged_out:
        best_dir = a.out / "adapter_best"
        if best_dir.exists() and best and best["step"] > 0:
            set_peft_model_state_dict(model, load_file(best_dir / "adapter_model.safetensors"))
            merged = model.merge_and_unload()
        else:  # RL never beat the SFT model on dev: ship the SFT model unchanged
            print("no step beat the SFT model on dev; the merged model is the SFT model", flush=True)
            merged = model.unload()
        merged.to(torch.bfloat16 if bf16 else torch.float16).save_pretrained(a.merged_out, safe_serialization=True)
        tok.save_pretrained(a.merged_out)
        print("merged model saved to", a.merged_out, flush=True)


if __name__ == "__main__":
    main()
