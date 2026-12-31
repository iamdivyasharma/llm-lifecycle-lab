"""Single-sample accuracy and majority vote (self-consistency) over executed program values, from sampled runs.

    python scripts/finqa_vote.py --runs pilot-t1-sft-qwen3-1.7b pilot-t1-grpo-qwen3-1.7b --out results/finreason/grpo/vote.md

A completion votes with the value its program executes to, if the verifier accepts the program (grounded in the
report, runs); maj@k takes the most common value among the first k samples. Numeric questions only.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from finreason.finqa import context, load
from finreason.verifier import verify


def votes(path: Path, examples: dict, ks=(1, 4, 8)) -> tuple[dict, int]:
    hits, n = dict.fromkeys(ks, 0), 0
    for r in map(json.loads, path.open()):
        if r["yes_no"]:
            continue
        n += 1
        e = examples[r["id"]]
        cands = []
        for c, s in zip(r["completions"], r["scores"], strict=True):
            v = verify(c, e.answer, e.table_lists, context=context(e), question=e.question, check_answer=False)
            ok = v.executed and v.reason in ("correct", "wrong value") and isinstance(v.value, (int, float))
            cands.append((f"{float(v.value):.6g}", bool(s["correct_executed"])) if ok else None)
        for k in ks:
            sub = [x for x in cands[:k] if x]
            if sub:
                top = collections.Counter(x[0] for x in sub).most_common(1)[0][0]
                hits[k] += next(x[1] for x in sub if x[0] == top)
    return {k: v / n for k, v in hits.items()}, n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/finreason/eval"))
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--cache", default="data/finqa")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    ex = {e.id: e for e in load(a.split, a.cache)}
    L = ["| Run | Questions | 1 sample (temperature 1.0) | Majority of 4 | Majority of 8 |", "| --- | --- | --- | --- | --- |"]
    for run in a.runs:
        h, n = votes(a.root / run / "records.jsonl", ex)
        L.append(f"| {run} | {n} | {100 * h[1]:.1f}% | {100 * h[4]:.1f}% | {100 * h[8]:.1f}% |")
    a.out.write_text("Answer taken from the executed program; numeric questions.\n\n" + "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
