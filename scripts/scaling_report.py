"""Stage 3 report: loss curves of the three sizes, compute frontier and power-law fit, plus samples.

    python scripts/scaling_report.py --runs results/pretrain_S.json results/pretrain_M.json results/pretrain_L.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lifecycle.scaling import fit_power_law, frontier, predict


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    runs = [json.loads(r.read_text(encoding="utf-8")) for r in a.runs]
    pts = [(e["flops"], e["val_loss"]) for r in runs for e in r["log"]]
    fr = frontier(pts)
    fit = fit_power_law(fr)
    L = ["# Stage 3: pre-training from scratch and a mini scaling study", "",
         "| Size | Non-embedding params | Tokens | Final val loss | Perplexity | Tokens/s (T4) | Minutes | Peak GPU memory |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    import math

    for r in runs:
        last = r["log"][-1]
        L.append(f"| {r['size']} | {r['non_embedding_params'] / 1e6:.1f}M | {r['tokens'] / 1e6:.0f}M | {last['val_loss']:.3f} | "
                 f"{math.exp(last['val_loss']):.1f} | {last['tokens_per_s']:,.0f} | {last['minutes']:.0f} | {r['peak_memory_gb'] or 0:.1f} GB |")
    L += ["", f"Compute frontier fit: **L(C) = {fit['E']:.2f} + {fit['A']:.3g} · C^(-{fit['alpha']:.3f})** (C in FLOPs = 6·N·D).",
          f"Extrapolation, to be read with care: 10x more compute than the largest run -> predicted loss {predict(fit, max(c for c, _ in pts) * 10):.3f}.", "",
          "Which size was best at each compute level (frontier points): "
          + ", ".join(f"{c:.1e} FLOPs -> {next(r['size'] for r in runs for e in r['log'] if e['flops'] == c and e['val_loss'] == lo)}" for c, lo in fr)]
    (a.out / "pretrain_scaling.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (a.out / "pretrain_scaling.json").write_text(json.dumps({"fit": fit, "frontier": fr}, indent=2), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
