"""Training curves and a one-page run card for a finqa_grpo.py run (plus SFT seed spread and timings, if present).

    python scripts/finqa_grpo_report.py --run runs/grpo --eval-root results/finreason/eval --timings timings.json \
        --out results/finreason/grpo
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln] if p.exists() else []


def smooth(xs: list[float], k: int = 10) -> list[float]:
    return [sum(xs[max(0, i - k + 1): i + 1]) / len(xs[max(0, i - k + 1): i + 1]) for i in range(len(xs))]


def plot(steps: list[dict], dev: list[dict], grads: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    s = [r["step"] for r in steps]
    panels = [("reward", "Mean reward (training samples)"), ("learning_signal", "Questions with a learning signal"),
              ("grad_norm", "Gradient norm (before clipping)"), ("completion_tokens", "Completion length (tokens)")]
    for a_, (k, title) in zip(ax.flat, panels, strict=False):
        ys = [r[k] if r[k] is not None else float("nan") for r in steps]
        a_.plot(s, ys, alpha=0.3, color="#4C72B0")
        a_.plot(s, smooth(ys), color="#4C72B0")
        a_.set_title(title)
        a_.set_xlabel("step")
    kl = [(r["step"], r["kl_per_token"]) for r in steps if r.get("kl_per_token") is not None]
    a_ = ax.flat[4]
    if kl:
        a_.plot(*zip(*kl, strict=True), marker="o", color="#DD8452")
    a_.set_title("KL to the SFT model (per token)")
    a_.set_xlabel("step")
    a_ = ax.flat[5]
    if dev:
        a_.plot([d["step"] for d in dev], [100 * d["dev_accuracy_executed"] for d in dev], marker="o", label="answer from executed program")
        a_.plot([d["step"] for d in dev], [100 * d["dev_accuracy"] for d in dev], marker="o", label="strict")
        a_.legend()
    a_.set_title("Dev accuracy (%), greedy")
    a_.set_xlabel("step")
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=120)
    if grads:
        kinds = [k for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj") if k in grads[0]]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for k in kinds:
            ax[0].plot([g["step"] for g in grads], [g[k] for g in grads], marker=".", label=k)
        ax[0].set_title("Gradient norm by module")
        ax[0].legend(fontsize=8)
        for k in ("layers_early", "layers_middle", "layers_late"):
            if k in grads[0]:
                ax[1].plot([g["step"] for g in grads], [g[k] for g in grads], marker=".", label=k.replace("layers_", ""))
        ax[1].set_title("Gradient norm by depth (thirds of the layers)")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(out / "gradients.png", dpi=120)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--eval-root", type=Path, default=None)
    p.add_argument("--timings", type=Path, default=None)
    p.add_argument("--units-per-hour", type=float, default=0, help="Colab compute units per hour, to estimate cost")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    steps, dev, grads = jsonl(a.run / "steps.jsonl"), jsonl(a.run / "dev.jsonl"), jsonl(a.run / "grads.jsonl")
    meta = json.loads((a.run / "train_meta.json").read_text())
    plot(steps, dev, grads, a.out)
    L = ["# GRPO run card", "", f"- GPU: {meta['gpu']} ({meta['precision']}); training minutes: {meta['minutes']:.1f}; "
         f"steps: {meta['steps_done']}; training questions: {meta['training_questions']:,}"]
    if "peak_training_gpu_gb" in meta:
        L[-1] += f"; peak training memory: {meta['peak_training_gpu_gb']:.1f} GB (vLLM's share of the GPU not included)"
    st = meta["settings"]
    L.append(f"- Per step: {st['prompts']} questions x {st['group']} samples at temperature {st['temperature']}; lr {st['lr']}; "
             f"LoRA rank {st['rank']}; KL penalty {st['beta']}")
    if steps:
        first, last = steps[: min(10, len(steps))], steps[-min(10, len(steps)):]
        def m(rs, k):
            vals = [r[k] for r in rs if r[k] is not None]
            return sum(vals) / len(vals) if vals else float("nan")
        L.append(f"- Mean training reward, first 10 vs last 10 steps: {m(first, 'reward'):.3f} -> {m(last, 'reward'):.3f}; "
                 f"learning signal {100 * m(first, 'learning_signal'):.0f}% -> {100 * m(last, 'learning_signal'):.0f}%")
        L.append(f"- Seconds per step: sampling {m(steps, 'seconds_sampling'):.1f}, training {m(steps, 'seconds_training'):.1f}")
    if meta.get("best"):
        b = meta["best"]
        L.append(f"- Best dev step (chosen on dev only): {b['step']} with {100 * b['dev_accuracy_executed']:.1f}% "
                 f"(answer from executed program), {100 * b['dev_accuracy']:.1f}% strict; step 0 is the SFT model")
    L += ["", "| Dev check at step | Strict | Answer from executed program |", "| --- | --- | --- |"]
    L += [f"| {d['step']} | {100 * d['dev_accuracy']:.1f}% | {100 * d['dev_accuracy_executed']:.1f}% |" for d in dev]
    if a.eval_root:
        seeds = []
        for f in sorted(a.eval_root.glob("sft*qwen3-1.7b/summary.json")):
            s = json.loads(f.read_text())
            if s["samples_per_question"] == 1 and s["split"] == "test":
                seeds.append((f.parent.name, s["accuracy"], s["accuracy_executed_answer"]))
        if len(seeds) > 1:
            acc, ex = [x[1] for x in seeds], [x[2] for x in seeds]
            L += ["", f"## SFT across {len(seeds)} seeds (test, greedy)", "", "| Run | Strict | Answer from executed program |", "| --- | --- | --- |"]
            L += [f"| {n} | {100 * x:.1f}% | {100 * y:.1f}% |" for n, x, y in seeds]
            L.append(f"| **mean +- sd** | **{100 * statistics.mean(acc):.1f} +- {100 * statistics.stdev(acc):.1f}** | "
                     f"**{100 * statistics.mean(ex):.1f} +- {100 * statistics.stdev(ex):.1f}** |")
    if a.timings and a.timings.exists():
        t = json.loads(a.timings.read_text())
        if "grpo" in t:  # a disconnect can kill a session before its time is written; the run's own log has the total
            t["grpo"] = max(t["grpo"], meta["minutes"] * 60 + sum(d.get("seconds", 0) for d in meta.get("dev_curve", [])))
        total = sum(t.values())
        L += ["", "## Wall-clock time", "", "| Phase | Minutes |", "| --- | --- |"]
        L += [f"| {k} | {v / 60:.1f} |" for k, v in t.items()] + [f"| **total** | **{total / 60:.1f}** |"]
        if a.units_per_hour:
            L.append(f"\nEstimated Colab compute units: {total / 3600 * a.units_per_hour:.1f} (at {a.units_per_hour} units/hour)")
    L += ["", "![curves](curves.png)", "", "![gradients](gradients.png)"]
    (a.out / "run_card.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
