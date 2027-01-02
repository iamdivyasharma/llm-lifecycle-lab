"""Figure for the RMSNorm kernel benchmark, from results/kernels/rmsnorm.json.

    python scripts/kernel_figure.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
IMPLS = [("eager", "PyTorch eager", "#b4b4b4"), ("torch.compile", "torch.compile", "#f47230"),
         ("liger-kernel", "Liger-Kernel", "#00b894"), ("triton (ours)", "Triton (ours)", "#257de0")]
PEAK = 320  # T4 memory bandwidth, GB/s

d = json.loads(Path("results/kernels/rmsnorm.json").read_text())
shapes = sorted({(r["tokens"], r["hidden"]) for r in d["op"]})
bw = {(r["impl"], r["tokens"], r["hidden"]): r["fwd_bwd_GBps"] for r in d["op"]}
fig, ax = plt.subplots(figsize=(12, 4.6))
w = 0.2
for j, (key, label, color) in enumerate(IMPLS):
    xs = [i + (j - 1.5) * w for i in range(len(shapes))]
    ax.bar(xs, [bw[(key, t, h)] for t, h in shapes], width=w * 0.92, color=color, label=label, edgecolor="white", linewidth=1)
ax.axhline(PEAK, color=INK2, linewidth=1, linestyle="--")
ax.text(len(shapes) - 0.5, PEAK + 5, "T4 peak 320 GB/s", ha="right", color=INK2, fontsize=9)
ax.set_xticks(range(len(shapes)), [f"{t:,} x {h:,}" for t, h in shapes], fontsize=9)
ax.set_xlabel("input shape (tokens x hidden size), fp16", color=INK2)
ax.set_ylabel("effective bandwidth, forward + backward (GB/s)", color=INK2)
ax.set_ylim(0, 360)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(colors=INK2, labelcolor=INK, length=0)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=4, loc="upper left")
ax.set_title("Fused RMSNorm in Triton: 9.4x PyTorch eager, 1.14x torch.compile, on par with Liger-Kernel (NVIDIA T4)",
             color=INK, fontsize=12, loc="left")
fig.tight_layout()
fig.savefig("results/kernels/rmsnorm_bandwidth.png", dpi=150)
