"""Paired comparison of one run against others on the same questions: difference, bootstrap CI, exact McNemar.

    python scripts/finqa_compare.py --run sft-qwen3-1.7b --against qwen3-1.7b qwen3-8b-awq --out results/finreason/sft/compare.md
"""

from __future__ import annotations

import argparse
import json
import random
from math import comb
from pathlib import Path

METRICS = {"Accuracy": lambda s: s["reward"] == 1.0, "Answer taken from the executed program": lambda s: s["correct_executed"]}


def records(root: Path, run: str) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, (root / run / "records.jsonl").open())}


def mcnemar(wins: int, losses: int) -> float:
    n, k = wins + losses, min(wins, losses)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


def compare(a: list[int], b: list[int], reps: int = 4000, seed: int = 0) -> dict:
    rng, n = random.Random(seed), len(a)
    d = [x - y for x, y in zip(a, b, strict=True)]
    boot = sorted(sum(rng.choice(d) for _ in range(n)) / n for _ in range(reps))
    wins, losses = sum(x > y for x, y in zip(a, b, strict=True)), sum(x < y for x, y in zip(a, b, strict=True))
    return {"a": sum(a) / n, "b": sum(b) / n, "diff": sum(d) / n, "ci": (boot[int(0.025 * reps)], boot[int(0.975 * reps) - 1]),
            "wins": wins, "losses": losses, "p": mcnemar(wins, losses)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/finreason/eval"))
    p.add_argument("--run", required=True)
    p.add_argument("--against", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    mine = records(a.root, a.run)
    L = [f"# {a.run} vs baselines (paired, same {len(mine):,} questions; 95% bootstrap CI; exact McNemar)", "",
         "| Against | Metric | This run | Baseline | Difference [95% CI] | Wins / losses | p |", "| --- | --- | --- | --- | --- | --- | --- |"]
    out = {}
    for other in a.against:
        theirs = records(a.root, other)
        ids = sorted(set(mine) & set(theirs))
        if len(ids) != len(mine):
            raise SystemExit(f"{other} covers {len(ids)} of {len(mine)} questions")
        for name, f in METRICS.items():
            r = compare([int(f(mine[i]["scores"][0])) for i in ids], [int(f(theirs[i]["scores"][0])) for i in ids])
            out[f"{other} | {name}"] = r
            L.append(f"| {other} | {name} | {100 * r['a']:.1f}% | {100 * r['b']:.1f}% | {100 * r['diff']:+.1f} [{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}] | "
                     f"{r['wins']} / {r['losses']} | {r['p']:.2g} |")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L) + "\n")
    a.out.with_suffix(".json").write_text(json.dumps(out, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
