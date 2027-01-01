"""Re-score saved TAT-QA runs with thousands separators stripped from the Program line (post-hoc, reported apart).

    python scripts/tatqa_rescore.py --root results/finreason/tatqa --out results/finreason/tatqa/separators.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from finreason.tatqa import load, score, strip_thousands

spec = importlib.util.spec_from_file_location("cmp", Path(__file__).with_name("finqa_compare.py"))
cmp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmp)

PAIRS = [("sft-qwen3-1.7b", "qwen3-1.7b"), ("grpo-qwen3-1.7b", "sft-qwen3-1.7b"), ("sft-qwen3-1.7b", "qwen3-8b-awq"),
         ("sft-qwen3-4b", "qwen3-4b-instruct-2507"), ("sft-qwen3-4b", "qwen3-8b-awq"),
         ("sft-full-qwen3-1.7b", "sft-qwen3-1.7b"), ("sft-qlora-qwen3-1.7b", "sft-qwen3-1.7b")]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/finreason/tatqa"))
    p.add_argument("--cache", default="data/tatqa")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    qs = {e.id: (e, s) for e, s in load("dev", a.cache)}
    fixed, strict = {}, {}
    for d in sorted(x for x in a.root.iterdir() if (x / "records.jsonl").exists()):
        recs = [json.loads(ln) for ln in (d / "records.jsonl").open()]
        strict[d.name] = {r["id"]: bool(r["scores"][0]["correct_executed"]) for r in recs}
        fixed[d.name] = {r["id"]: score(*qs[r["id"]], strip_thousands(r["completions"][0]))["correct_executed"] for r in recs}
    L = ["# TAT-QA with thousands separators stripped from the Program line (post-hoc)", "",
         "Answer taken from the executed program, 718 arithmetic dev questions, greedy. The strict column is the score as "
         "evaluated; the second column applies only `strip_thousands` (73,260 -> 73260 inside the program). The fix came from "
         "error analysis of these same results, so it is reported beside the strict number, never instead of it.", "",
         "| Run | Strict | Separators stripped | Answers changed |", "| --- | --- | --- | --- |"]
    for r in sorted(fixed, key=lambda k: -sum(fixed[k].values())):
        s_, f_ = strict[r], fixed[r]
        L.append(f"| {r} | {100 * sum(s_.values()) / len(s_):.1f}% | {100 * sum(f_.values()) / len(f_):.1f}% | "
                 f"{sum(f_[i] and not s_[i] for i in f_)} |")
    L += ["", "| Comparison (separators stripped) | Difference [95% CI] | Wins / losses | p |", "| --- | --- | --- | --- |"]
    out = {}
    for x, y in PAIRS:
        if x in fixed and y in fixed:
            ids = sorted(fixed[x])
            c = cmp.compare([int(fixed[x][i]) for i in ids], [int(fixed[y][i]) for i in ids])
            out[f"{x} vs {y}"] = c
            L.append(f"| {x} vs {y} | {100 * c['diff']:+.1f} [{100 * c['ci'][0]:+.1f}, {100 * c['ci'][1]:+.1f}] | {c['wins']} / {c['losses']} | {c['p']:.2g} |")
    a.out.write_text("\n".join(L) + "\n")
    a.out.with_suffix(".json").write_text(json.dumps(out, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
