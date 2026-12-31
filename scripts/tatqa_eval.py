"""Evaluate a model on TAT-QA arithmetic questions (out of distribution for FinQA-trained models), with vLLM.

    python scripts/tatqa_eval.py --model /path/to/model_sft --shots 0 --out results/finreason/tatqa/sft-qwen3-1.7b

Same prompt as FinQA (system prompt; --shots worked examples taken from FinQA train), greedy decoding.
Records have the same score fields as finqa_eval.py, so finqa_compare.py works on them.
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

from finreason.evaluate import chat_messages, shots_from
from finreason.finqa import load as load_finqa
from finreason.tatqa import load, score


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--shots", type=int, default=3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--max-model-len", type=int, default=6144)
    p.add_argument("--gpu-mem", type=float, default=0.90)
    p.add_argument("--cache", default="data/tatqa")
    p.add_argument("--finqa-cache", default="data/finqa")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    config = {"model": a.model, "shots": a.shots, "limit": a.limit, "max_tokens": a.max_tokens, "dataset": "tatqa-dev-arithmetic"}
    done = a.out / "summary.json"
    if done.exists() and json.loads(done.read_text()).get("config") == config:
        print("already done with the same settings:", a.out)
        return
    from vllm import LLM, SamplingParams

    qs = load("dev", a.cache)
    qs = qs[: a.limit] if a.limit else qs
    shots = shots_from(load_finqa("train", a.finqa_cache))[: a.shots]
    llm = LLM(model=a.model, dtype="float16", max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem, seed=0)
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=a.max_tokens, seed=0)
    t = time.perf_counter()
    outs = llm.chat([chat_messages(e, shots) for e, _ in qs], sp, chat_template_kwargs={"enable_thinking": False})
    wall = time.perf_counter() - t
    records, gen_tokens = [], 0
    for (e, scale), o in zip(qs, outs, strict=True):
        gen_tokens += len(o.outputs[0].token_ids)
        text = o.outputs[0].text
        records.append({"id": e.id, "yes_no": False, "gold": e.answer, "scale": scale, "completions": [text],
                        "scores": [score(e, scale, text)]})
    n = len(records)
    by_scale = collections.defaultdict(list)
    for r in records:
        by_scale[r["scale"] or "none"].append(r["scores"][0]["correct_executed"])
    s = {"config": config, "model": a.model, "questions": n, "split": "tatqa-dev", "samples_per_question": 1,
         "accuracy": sum(r["scores"][0]["reward"] for r in records) / n,
         "accuracy_executed_answer": sum(r["scores"][0]["correct_executed"] for r in records) / n,
         "executed_by_scale": {k: [sum(v) / len(v), len(v)] for k, v in sorted(by_scale.items())},
         "program_line_rate": sum("Program:" in r["completions"][0] for r in records) / n,
         "output_tokens_per_s": gen_tokens / wall, "reasons": dict(collections.Counter(r["scores"][0]["reason"] for r in records).most_common()), "wall_s": wall}
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "records.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, default=str) + "\n")
    done.write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
