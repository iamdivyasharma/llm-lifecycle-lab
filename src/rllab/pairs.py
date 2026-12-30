"""Turn scored samples into training sets.

RFT (rejection-sampling fine-tuning): keep correct, well-formatted samples, at most `per_q` distinct
ones per question. DPO: for each question with both outcomes, (chosen = a correct sample,
rejected = an incorrect one).
"""

from __future__ import annotations

import random
from collections import defaultdict


def by_question(samples: list[dict]) -> dict[int, list[dict]]:
    g: dict[int, list[dict]] = defaultdict(list)
    for s in samples:
        g[s["i"]].append(s)
    return g


def rft_set(samples: list[dict], per_q: int = 2) -> list[dict]:
    out = []
    for group in by_question(samples).values():
        seen = set()
        for s in group:
            t = s["text"].strip()
            if s["correct"] and s["format"] and t not in seen:
                seen.add(t)
                out.append({"question": s["question"], "completion": t})
                if len(seen) >= per_q:
                    break
    return out


def dpo_set(samples: list[dict], per_q: int = 2, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for group in by_question(samples).values():
        good = [s for s in group if s["correct"] and s["format"]]
        bad = [s for s in group if not s["correct"]]
        for k in range(min(per_q, len(good), len(bad))):
            out.append({"question": group[0]["question"], "chosen": good[k]["text"].strip(), "rejected": bad[k]["text"].strip()})
    rng.shuffle(out)
    return out


def solve_rates(samples: list[dict]) -> dict[int, float]:
    """Per-question share of correct samples: used to pick GRPO problems that are neither solved nor hopeless."""
    return {i: sum(s["correct"] for s in g) / len(g) for i, g in by_question(samples).items()}
