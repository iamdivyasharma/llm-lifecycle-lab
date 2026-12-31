"""Evaluate one model on FinQA with vLLM, scored by the hardened verifier.

    python scripts/finqa_eval.py --model Qwen/Qwen3-1.7B --split dev --limit 300 --n 8 --temperature 0.8 \
        --out results/finreason/eval/qwen3-1.7b-dev

Greedy decoding (n=1, temperature 0) measures accuracy; n samples at temperature > 0 measure pass@k and the share
of questions where some but not all samples are right, which is where RL gets a learning signal.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from finreason.evaluate import chat_messages, score, shots_from, summarize, text_prompt
from finreason.finqa import load


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--max-model-len", type=int, default=6144)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--gpu-mem", type=float, default=0.90)
    p.add_argument("--base", action="store_true", help="base model: plain-text prompt instead of a chat template")
    p.add_argument("--shots", type=int, default=3, help="worked examples in the prompt (0 for a fine-tuned model)")
    p.add_argument("--cache", default="data/finqa")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    config = {"model": a.model, "split": a.split, "limit": a.limit, "n": a.n, "temperature": a.temperature,
              "max_tokens": a.max_tokens, "base": a.base, "shots": a.shots}
    done = a.out / "summary.json"
    if done.exists() and json.loads(done.read_text()).get("config") == config:
        print("already done with the same settings:", a.out)
        return
    from vllm import LLM, SamplingParams

    exs = load(a.split, a.cache)
    exs = exs[: a.limit] if a.limit else exs
    shots = shots_from(load("train", a.cache))[: a.shots]
    llm = LLM(model=a.model, dtype="float16", tensor_parallel_size=a.tp, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_mem, enforce_eager=False, seed=0)
    sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=0.95 if a.temperature > 0 else 1.0,
                        max_tokens=a.max_tokens, seed=0)
    t = time.perf_counter()
    if a.base:
        outs = llm.generate([text_prompt(e, shots) for e in exs], sp)
    else:
        outs = llm.chat([chat_messages(e, shots) for e in exs], sp,
                        chat_template_kwargs={"enable_thinking": False})  # Qwen3: answer directly
    wall = time.perf_counter() - t
    records, gen_tokens = [], 0
    for e, o in zip(exs, outs, strict=True):
        texts = [c.text for c in o.outputs]
        gen_tokens += sum(len(c.token_ids) for c in o.outputs)
        records.append({"id": e.id, "yes_no": isinstance(e.answer, str), "gold": e.answer,
                        "completions": texts, "scores": [score(e, t_) for t_ in texts]})
    s = summarize(records)
    s.update({"config": config, "model": a.model, "split": a.split, "temperature": a.temperature, "wall_s": wall,
              "output_tokens": gen_tokens, "output_tokens_per_s": gen_tokens / wall})
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "records.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, default=str) + "\n")
    (a.out / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
