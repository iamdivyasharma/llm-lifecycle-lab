"""Full fine-tuning vs LoRA vs QLoRA: cost (from train_meta.json) and test accuracy with paired tests against LoRA.

    python scripts/finqa_methods_report.py --runs lora=runs/lora qlora=runs/qlora full=runs/full \
        --evals lora=sft-lora-qwen3-1.7b qlora=sft-qlora-qwen3-1.7b full=sft-full-qwen3-1.7b --out results/finreason/methods.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("cmp", Path(__file__).with_name("finqa_compare.py"))
cmp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmp)


def kv(items: list[str]) -> dict[str, str]:
    return dict(x.split("=", 1) for x in items)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="method=run_dir with train_meta.json")
    p.add_argument("--evals", nargs="+", required=True, help="method=eval run name under --root")
    p.add_argument("--root", type=Path, default=Path("results/finreason/eval"))
    p.add_argument("--reference", default="lora")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    runs, evals = kv(a.runs), kv(a.evals)
    recs = {m: cmp.records(a.root, r) for m, r in evals.items()}
    ref = recs[a.reference]
    ids = sorted(ref)
    L = ["# Full fine-tuning vs LoRA vs QLoRA (Qwen3-1.7B, same data, batches, loss and 1 epoch; test, greedy)", "",
         "| Method | GPU | Trained weights | Peak GPU memory | Minutes | Tokens/s | File to ship | Strict | Answer from executed program |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    out = {}
    for m, d in runs.items():
        meta = json.loads((Path(d) / "train_meta.json").read_text())
        r = recs[m]
        tps = meta["log"][-1].get("tokens_per_s", 0) if meta.get("log") else 0
        cells = []
        for name, f in cmp.METRICS.items():
            acc = sum(int(f(r[i]["scores"][0])) for i in ids) / len(ids)
            if m == a.reference:
                cells.append(f"{100 * acc:.1f}%")
            else:
                c = cmp.compare([int(f(r[i]["scores"][0])) for i in ids], [int(f(ref[i]["scores"][0])) for i in ids])
                cells.append(f"{100 * acc:.1f}% ({100 * c['diff']:+.1f} [{100 * c['ci'][0]:+.1f}, {100 * c['ci'][1]:+.1f}], p = {c['p']:.2g})")
                out[f"{m} | {name}"] = c
        size = meta.get("trained_artifact_mb", 0)
        ship = f"{size / 1000:.2f} GB" if size > 1000 else f"{size:.0f} MB"
        share = 100 * meta["trainable_params"] / meta["total_params"]
        L.append(f"| {m} | {meta.get('gpu', '?')} | {meta['trainable_params'] / 1e6:,.1f}M ({share:.2f}%) | "
                 f"{meta.get('peak_gpu_gb', 0):.1f} GB | {meta['minutes']:.1f} | {tps:,.0f} | {ship}")
        L[-1] += f" | {cells[0]} | {cells[1]} |"
    L += ["", f"Differences are against {a.reference} on the same {len(ids):,} questions (95% bootstrap CI, exact McNemar). "
          "QLoRA trains against a 4-bit base and is merged into the 16-bit base for evaluation, the usual way it is deployed."]
    a.out.write_text("\n".join(L) + "\n")
    a.out.with_suffix(".json").write_text(json.dumps(out, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
