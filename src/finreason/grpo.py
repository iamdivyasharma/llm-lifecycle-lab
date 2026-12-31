"""GRPO pieces for the FinQA environment, kept free of GPU and vLLM code so they can be unit-tested on CPU.

One step: sample G completions for each of B questions, score each with the verifier, centre the rewards inside
each question's group (the group mean is the baseline, so no value network is needed), and push up the
log-probability of completions that beat their group and down those that fell short.

Choices, and why:
- Advantage = reward - group mean, not divided by the group's standard deviation. Dividing up-weights questions that
  are nearly all right or all wrong (tiny std), a bias pointed out in "Understanding R1-Zero-like training"
  (Dr. GRPO, Liu et al. 2025).
- Loss normalised by the total number of completion tokens in the step (token-level, as in DAPO), so long
  completions are not under-weighted.
- One gradient step per batch of samples (fully on-policy), so the PPO ratio is 1 and no clipping is needed.
- Groups where every sample got the same reward give zero advantage; they are dropped before the backward pass.
"""

from __future__ import annotations

from finreason.env import messages
from finreason.evaluate import score
from finreason.finqa import Example

IGNORE = -100
FULL, EXECUTED_ONLY = 1.0, 0.75


def reward(ex: Example, completion: str) -> tuple[float, dict]:
    """1.0: right program and the typed answer agrees. 0.75: right program, typed answer wrong (a calculator would
    still give the right result). 0: anything else, including every grounding and format failure of verifier v2."""
    s = score(ex, completion)
    r = FULL if s["reward"] == 1.0 else EXECUTED_ONLY if s["correct_executed"] else 0.0
    return r, s


def group_advantages(rewards: list[float], group: int) -> list[float]:
    if len(rewards) % group:
        raise ValueError("rewards must be a whole number of groups")
    out = []
    for i in range(0, len(rewards), group):
        g = rewards[i: i + group]
        m = sum(g) / group
        out += [r - m for r in g]
    return out


def prompt_ids(tokenizer, ex: Example) -> list[int]:
    """Exactly the prompt the SFT model was trained on (sft.encode) and evaluated with (--shots 0)."""
    text = tokenizer.apply_chat_template(messages(ex), add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def training_items(prompts: list[list[int]], completions: list[list[int]], advantages: list[float]) -> list[dict]:
    """One item per completion with a non-zero advantage; labels mark the completion tokens to score."""
    items = []
    for p, c, a in zip(prompts, completions, advantages, strict=True):
        if a != 0 and c:
            items.append({"input_ids": p + c, "labels": [IGNORE] * len(p) + c, "adv": a})
    return items


def token_logprobs(core, ids, mask, labels):
    """Log-probability of each completion token, computing the vocabulary projection only on those tokens
    (the full-sequence logits would be ~3.7 GB per batch). Returns (logp per token, row index per token)."""
    import torch.nn.functional as F

    h = core.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
    tgt = labels[:, 1:]
    keep = tgt != IGNORE
    logits = core.lm_head(h[keep]).float()
    logp = F.log_softmax(logits, dim=-1).gather(-1, tgt[keep].unsqueeze(-1)).squeeze(-1)
    return logp, keep.nonzero()[:, 0]


def pg_loss(logp, rows, adv, ref_logp=None, beta: float = 0.0):
    """Summed (not averaged) policy-gradient loss over tokens; the caller divides by the step's token count.
    With beta > 0 adds the k3 KL estimate to the reference (exp(r) - r - 1, r = ref - policy), as in DeepSeekMath."""
    loss = -(adv[rows] * logp).sum()
    kl = None
    if ref_logp is not None:
        r = ref_logp - logp
        kl = (r.exp() - r - 1)
        if beta:
            loss = loss + beta * kl.sum()
    return loss, kl


def grad_groups(named_params) -> dict[str, float]:
    """Gradient norm per module type (q/k/v/o, gate/up/down) and per third of the layers: where the update lands."""
    import math

    acc: dict[str, float] = {}
    layers = [int(n.split("layers.")[1].split(".")[0]) for n, p in named_params if "layers." in n and p.grad is not None]
    top = max(layers) + 1 if layers else 1
    for n, p in named_params:
        if p.grad is None:
            continue
        sq = float(p.grad.float().pow(2).sum())
        kind = next((k for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj") if k in n), "other")
        acc[kind] = acc.get(kind, 0.0) + sq
        if "layers." in n:
            third = ("early", "middle", "late")[min(2, 3 * int(n.split("layers.")[1].split(".")[0]) // top)]
            acc[f"layers_{third}"] = acc.get(f"layers_{third}", 0.0) + sq
    return {k: math.sqrt(v) for k, v in acc.items()}
