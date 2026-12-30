"""Verifiable reward for GSM8K: is the final number right? No judge model.

The model is asked to end with "Answer: <number>". Reward = 1.0 for the correct number in that format.
A correct number without the requested format gets 0.5 during training only: enough signal early on,
but the format is still learned. Format errors are counted separately so reward hacking is visible.
"""

from __future__ import annotations

import re

ANSWER = re.compile(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", re.I)
NUMBER = re.compile(r"-?[\d,]*\.?\d+")


def to_number(s: str) -> float | None:
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def gold_answer(solution: str) -> float:
    """GSM8K reference solutions end with '#### <number>'."""
    return float(solution.split("####")[-1].strip().replace(",", ""))


def extract(text: str) -> tuple[float | None, bool]:
    """(number, followed_format). Falls back to the last number in the text."""
    m = ANSWER.findall(text)
    if m:
        return to_number(m[-1]), True
    nums = NUMBER.findall(text)
    return (to_number(nums[-1]) if nums else None), False


def is_correct(text: str, gold: float, tol: float = 1e-4) -> bool:
    pred, _ = extract(text)
    return pred is not None and abs(pred - gold) <= tol * max(1.0, abs(gold))


def reward(text: str, gold: float) -> float:
    pred, fmt = extract(text)
    if pred is None or abs(pred - gold) > 1e-4 * max(1.0, abs(gold)):
        return 0.0
    return 1.0 if fmt else 0.5
