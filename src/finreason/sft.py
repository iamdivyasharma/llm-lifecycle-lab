"""Supervised fine-tuning data for the FinQA environment: chat prompt in, gold calculation out, loss on the answer only."""

from __future__ import annotations

import random

from finreason.env import messages
from finreason.finqa import Example

IGNORE = -100


def answer_text(ex: Example) -> str:
    if isinstance(ex.answer, str):
        return ex.answer
    v = float(ex.answer)
    return f"{v:.5f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v))


def target(ex: Example) -> str:
    """The completion the model learns: the gold program and its value (the format the verifier asks for)."""
    return f"Program: {ex.program}\nAnswer: {answer_text(ex)}"


def encode(tokenizer, ex: Example, max_len: int = 2048) -> dict | None:
    """Token ids for prompt + target, with labels masked (-100) on the prompt so only the answer is learned."""
    prompt = tokenizer.apply_chat_template(messages(ex), add_generation_prompt=True, tokenize=False,
                                           enable_thinking=False)
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tokenizer(target(ex) + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(t_ids) > max_len:
        return None
    return {"input_ids": p_ids + t_ids, "labels": [IGNORE] * len(p_ids) + t_ids}


def batches(items: list[dict], max_tokens: int, seed: int = 0) -> list[list[dict]]:
    """Group similar lengths so padding is small; each batch holds at most max_tokens after padding."""
    order = sorted(items, key=lambda r: len(r["input_ids"]))
    out, cur = [], []
    for r in order:
        if cur and (len(cur) + 1) * len(r["input_ids"]) > max_tokens:
            out.append(cur)
            cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    random.Random(seed).shuffle(out)
    return out


def collate(batch: list[dict], pad_id: int):
    import torch

    n = max(len(r["input_ids"]) for r in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, r in enumerate(batch):
        k = len(r["input_ids"])
        ids[i, :k] = torch.tensor(r["input_ids"])
        labels[i, :k] = torch.tensor(r["labels"])
        mask[i, :k] = 1
    return ids, labels, mask
