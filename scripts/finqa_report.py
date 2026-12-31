"""Collect every finqa_eval.py summary under a folder into one comparison table.

    python scripts/finqa_report.py --root results/finreason/eval --out results/finreason
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def shots(r: dict) -> int:
    return r.get("config", {}).get("shots", 3)


def name(r: dict) -> str:
    m = r["model"]
    return f"{m} (fine-tuned: {r['run']})" if m.startswith("/") else m


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/finreason/eval"))
    p.add_argument("--out", type=Path, default=Path("results/finreason"))
    a = p.parse_args()
    runs = [json.loads(f.read_text()) | {"run": f.parent.name} for f in sorted(a.root.glob("*/summary.json"))]
    skipped = [json.loads(f.read_text()) | {"run": f.parent.name} for f in sorted(a.root.glob("*/skipped.json"))]
    greedy = sorted([r for r in runs if r["samples_per_question"] == 1], key=lambda r: -r["accuracy"])
    sampled = sorted([r for r in runs if r["samples_per_question"] > 1], key=lambda r: -r.get("pass@8", 0))
    L = ["# FinQA results (hardened verifier v2; same prompt for every model)", ""]
    if greedy:
        L += ["## Greedy accuracy", "",
              "| Model | Worked examples | Split | Questions | Accuracy | Answer taken from the executed program | Plain FinQA rule | Program line given | Output tokens/s | Top failure |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in greedy:
            fails = {k: v for k, v in r["reasons"].items() if k != "correct"}
            top = max(fails, key=fails.get) if fails else "-"
            L.append(f"| {name(r)} | {shots(r)} | {r['split']} | {r['questions']:,} | {100 * r['accuracy']:.1f}% | {100 * r.get('accuracy_executed_answer', float('nan')):.1f}% | "
                     f"{100 * r.get('accuracy_plain_finqa_rule', float('nan')):.1f}% | {100 * r.get('program_line_rate', float('nan')):.0f}% | {r.get('output_tokens_per_s', float('nan')):,.0f} | {top} |")
    if sampled:
        L += ["", "## Student pilot (sampled, numeric questions)", "",
              "| Model | Worked examples | Temperature | Split | Questions | Samples | Mean sample accuracy | pass@8 | Questions with a learning signal |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in sampled:
            L.append(f"| {name(r)} | {shots(r)} | {r.get('temperature', '-')} | {r['split']} | {r['questions']:,} | {r['samples_per_question']} | {100 * r['mean_sample_accuracy']:.1f}% | "
                     f"{100 * r['pass@8']:.1f}% | {100 * r['informative_share']:.1f}% |")
        L += ["", "A question gives GRPO a learning signal only when some but not all of its samples are correct."]
    if skipped:
        L += ["", "## Skipped", "", "| Model | Reason |", "| --- | --- |"] + [f"| {s['model']} | {s['reason'][:160]} |" for s in skipped]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "baselines.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
