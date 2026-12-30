"""GSM8K loading and the prompt used by every method (so differences come from training, not prompting)."""

from __future__ import annotations

SYSTEM = "Solve the math problem step by step. End with a final line of the form 'Answer: <number>'."


def messages(question: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]


def sft_target(solution: str) -> str:
    """Reference solution rewritten into the prompt's format: calculator tags removed, '#### n' -> 'Answer: n'."""
    import re

    body, ans = solution.split("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"{body}\nAnswer: {ans.strip()}"


def load_gsm8k(split: str, limit: int | None = None, seed: int = 0):
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    if limit:
        ds = ds.shuffle(seed=seed).select(range(min(limit, len(ds))))
    from rllab.reward import gold_answer

    return [{"question": r["question"], "solution": r["answer"], "gold": gold_answer(r["answer"])} for r in ds]
