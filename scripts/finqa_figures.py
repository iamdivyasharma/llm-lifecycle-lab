"""Figures for the FinReason README, read from results/finreason (run after every results update).

    python scripts/finqa_figures.py --out results/finreason/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b4b4b4"  # ours, second series, prompted baselines
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
R = Path("results/finreason")


def style(ax, xlabel=None):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2)


def summary(run: str, root: Path = R / "eval") -> dict:
    return json.loads((root / run / "summary.json").read_text())


def barh(ax, labels, values, colors, fmt="{:.1f}%", xmax=100):
    y = range(len(labels))
    ax.barh(list(y), values, color=colors, height=0.62, edgecolor="white", linewidth=2)
    ax.set_yticks(list(y), labels)
    for i, v in enumerate(values):
        ax.text(v + xmax * 0.01, i, fmt.format(v), va="center", color=INK, fontsize=9)
    ax.set_xlim(0, xmax)


def headline(out: Path) -> None:
    runs = [("Qwen3-0.6B", "qwen3-0.6b", 0), ("Qwen2.5-1.5B", "qwen2.5-1.5b-instruct", 0), ("Qwen3-1.7B", "qwen3-1.7b", 0),
            ("Qwen2.5-7B (4-bit)", "qwen2.5-7b-instruct-awq", 0), ("Llama-3.1-8B (4-bit)", "llama3.1-8b-instruct-awq", 0),
            ("Qwen3-4B", "qwen3-4b-instruct-2507", 0), ("Qwen3-8B (4-bit)", "qwen3-8b-awq", 0),
            ("Qwen3-1.7B + SFT", "sft-qwen3-1.7b", 1), ("Qwen3-1.7B + SFT + GRPO", "grpo-qwen3-1.7b", 1),
            ("Qwen3-4B + SFT", "sft-qwen3-4b", 1)]
    rows = sorted(((n, summary(r), ours) for n, r, ours in runs), key=lambda x: x[1]["accuracy"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for ax, key, title in ((axes[0], "accuracy", "Strict (program and typed answer right)"),
                           (axes[1], "accuracy_executed_answer", "Answer taken from the executed program")):
        barh(ax, [n for n, _, _ in rows], [100 * s[key] for _, s, _ in rows], [BLUE if o else GRAY for _, _, o in rows])
        style(ax, "accuracy on 1,147 FinQA test questions")
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    fig.suptitle("Fine-tuned small models vs prompted larger ones (blue: fine-tuned; grey: prompted with 3 worked examples)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "finqa_models.png", dpi=150)


def methods(out: Path) -> None:
    names = ["LoRA", "QLoRA", "Full fine-tuning"]
    runs = ["sft-lora-qwen3-1.7b", "sft-qlora-qwen3-1.7b", "sft-full-qwen3-1.7b"]
    acc = [100 * summary(r)["accuracy_executed_answer"] for r in runs]
    metas = [json.loads((R / "methods" / r / "train_meta.json").read_text()) for r in runs]
    mem = [m["peak_gpu_gb"] for m in metas]
    size = [m["trained_artifact_mb"] for m in metas]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2), sharey=True)
    barh(axes[0], names, acc, [BLUE] * 3, xmax=100)
    axes[0].set_title("Test accuracy (executed answer)", color=INK, fontsize=11, loc="left")
    barh(axes[1], names, mem, [BLUE] * 3, fmt="{:.1f} GB", xmax=30)
    axes[1].set_title("Peak GPU memory in training", color=INK, fontsize=11, loc="left")
    axes[2].set_xscale("log")
    axes[2].barh(range(3), size, color=BLUE, height=0.62)
    for i, v in enumerate(size):
        axes[2].text(v * 1.15, i, f"{v / 1000:.2f} GB" if v > 1000 else f"{v:.0f} MB", va="center", color=INK, fontsize=9)
    axes[2].set_xlim(10, 40000)
    axes[2].set_title("File to ship (log scale)", color=INK, fontsize=11, loc="left")
    for ax in axes:
        style(ax)
    fig.suptitle("Qwen3-1.7B, same data and settings: LoRA matches full fine-tuning; QLoRA loses 3 points",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "finetuning_methods.png", dpi=150)


def sharpening(out: Path) -> None:
    import re

    rows = {}
    for ln in (R / "grpo" / "vote.md").read_text().splitlines():
        m = re.match(r"\| (pilot-t1-(sft|grpo)-qwen3-1.7b) \| \d+ \| ([\d.]+)% \| [\d.]+% \| ([\d.]+)% \|", ln)
        if m:
            rows[m.group(2)] = (float(m.group(3)), float(m.group(4)))
    vals = {}
    for k in ("sft", "grpo"):  # per-sample accuracy averaged over all 8 samples, numeric questions (as in grpo/README.md)
        recs = [json.loads(ln) for ln in (R / "eval" / f"pilot-t1-{k}-qwen3-1.7b" / "records.jsonl").open()]
        recs = [r for r in recs if not r["yes_no"]]
        per = sum(sum(bool(s["correct_executed"]) for s in r["scores"]) / len(r["scores"]) for r in recs) / len(recs)
        anyk = sum(any(s["correct_executed"] for s in r["scores"]) for r in recs) / len(recs)
        vals[k] = [100 * per, rows[k][1], 100 * anyk]
    metrics = ["One sample, temperature 1.0\n(average of 8)", "Majority vote\nof 8 samples", "Any of 8 right\n(pass@8)"]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = range(3)
    for j, (k, c, lab) in enumerate((("sft", GRAY, "SFT"), ("grpo", BLUE, "SFT + GRPO"))):
        xs = [i + (j - 0.5) * 0.36 for i in x]
        ax.bar(xs, vals[k], width=0.34, color=c, label=lab, edgecolor="white", linewidth=2)
        for xi, v in zip(xs, vals[k], strict=True):
            ax.text(xi, v + 1, f"{v:.1f}%", ha="center", color=INK, fontsize=9)
    ax.set_xticks(list(x), metrics)
    ax.set_ylim(0, 100)
    ax.set_ylabel("dev accuracy, answer from executed program", color=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelcolor=INK, length=0)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("GRPO made each sample more reliable but solved no new questions", color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(out / "grpo_sharpening.png", dpi=150)


def tatqa(out: Path) -> None:
    import re

    rows = {}
    for ln in (R / "tatqa" / "separators.md").read_text().splitlines():
        m = re.match(r"\| ([\w.\-]+) \| ([\d.]+)% \| ([\d.]+)% \|", ln)
        if m:
            rows[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    order = [("Qwen3-1.7B\nuntuned", "qwen3-1.7b"), ("Qwen3-1.7B\n+ SFT", "sft-qwen3-1.7b"),
             ("Qwen3-1.7B\n+ SFT + GRPO", "grpo-qwen3-1.7b"), ("Qwen3-4B\nuntuned", "qwen3-4b-instruct-2507"),
             ("Qwen3-4B\n+ SFT", "sft-qwen3-4b"), ("Qwen3-8B\nuntuned", "qwen3-8b-awq")]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    for j, (c, lab) in enumerate(((ORANGE, "Strict scoring"), (BLUE, "Thousands separators stripped (post-hoc)"))):
        xs = [i + (j - 0.5) * 0.38 for i in range(len(order))]
        vs = [rows[r][j] for _, r in order]
        ax.bar(xs, vs, width=0.36, color=c, label=lab, edgecolor="white", linewidth=2)
        for xi, v in zip(xs, vs, strict=True):
            ax.text(xi, v + 1, f"{v:.0f}%", ha="center", color=INK, fontsize=9)
    ax.set_xticks(range(len(order)), [n for n, _ in order])
    ax.set_ylim(0, 100)
    ax.set_ylabel("TAT-QA accuracy (718 questions)", color=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelcolor=INK, length=0)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_title("Out of distribution: fine-tuned models copied '73,260' into their programs; the reasoning transferred",
                 color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(out / "tatqa_transfer.png", dpi=150)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=R / "figures")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for f in (headline, methods, sharpening, tatqa):
        f(a.out)
    print("figures in", a.out)


if __name__ == "__main__":
    main()
