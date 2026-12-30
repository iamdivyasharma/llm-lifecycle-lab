"""Fast sampling and evaluation with vLLM (one GPU). Each call runs in its own process so GPU memory is freed.

    python -m rllab.generate --model Qwen/Qwen2.5-0.5B-Instruct --split test --out results/base_test.jsonl
    python -m rllab.generate --model ... --split train --limit 2000 --n 4 --temperature 0.8 --out runs/samples.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rllab.data import load_gsm8k, messages
from rllab.reward import extract, is_correct, reward


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    from vllm import LLM, SamplingParams

    rows = load_gsm8k(a.split, a.limit, a.seed)
    llm = LLM(model=a.model, dtype="half", max_model_len=2048, gpu_memory_utilization=0.85, seed=a.seed, enforce_eager=True)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(messages(r["question"]), tokenize=False, add_generation_prompt=True) for r in rows]
    sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=1.0 if a.temperature == 0 else 0.95,
                        max_tokens=a.max_tokens, seed=a.seed)
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp)
    wall = time.perf_counter() - t0

    a.out.parent.mkdir(parents=True, exist_ok=True)
    correct = fmt = total_tokens = 0
    majority_hits = 0
    with a.out.open("w", encoding="utf-8") as f:
        for i, (r, o) in enumerate(zip(rows, outs, strict=True)):
            votes: dict[float, int] = {}
            for j, c in enumerate(o.outputs):
                ok = is_correct(c.text, r["gold"])
                pred, follows = extract(c.text)
                correct += ok
                fmt += follows
                total_tokens += len(c.token_ids)
                if pred is not None:
                    votes[round(pred, 4)] = votes.get(round(pred, 4), 0) + 1
                f.write(json.dumps({"i": i, "j": j, "question": r["question"], "gold": r["gold"], "text": c.text,
                                    "correct": ok, "format": follows, "reward": reward(c.text, r["gold"]),
                                    "tokens": len(c.token_ids)}) + "\n")
            if votes:
                top = max(votes, key=votes.get)
                majority_hits += abs(top - r["gold"]) <= 1e-4 * max(1.0, abs(r["gold"]))
    n = len(rows) * a.n
    meta = {"model": a.model, "split": a.split, "problems": len(rows), "n": a.n, "temperature": a.temperature,
            "accuracy": correct / n, "majority_accuracy": majority_hits / len(rows) if a.n > 1 else None,
            "format_rate": fmt / n, "mean_tokens": total_tokens / n, "wall_s": wall, "tokens_per_s": total_tokens / wall}
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
