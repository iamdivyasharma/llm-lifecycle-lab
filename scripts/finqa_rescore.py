"""Re-score saved model outputs with the current verifier, on CPU (no new generation).

    python scripts/finqa_rescore.py --root results/finreason/eval

Rewrites each run's records.jsonl scores and summary.json, keeping speed figures and settings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from finreason.evaluate import score, summarize
from finreason.finqa import load


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/finreason/eval"))
    p.add_argument("--cache", default="data/finqa")
    a = p.parse_args()
    by_id = {e.id: e for s in ("dev", "test") for e in load(s, a.cache)}
    for f in sorted(a.root.glob("*/records.jsonl")):
        recs = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        for r in recs:
            r["scores"] = [score(by_id[r["id"]], c) for c in r["completions"]]
        old = json.loads((f.parent / "summary.json").read_text())
        new = summarize(recs)
        keep = {k: old[k] for k in ("config", "model", "split", "temperature", "wall_s", "output_tokens", "output_tokens_per_s") if k in old}
        (f.parent / "summary.json").write_text(json.dumps({**new, **keep}, indent=1), encoding="utf-8")
        f.write_text("".join(json.dumps(r, default=str) + "\n" for r in recs), encoding="utf-8")
        print(f"{f.parent.name}: accuracy {old['accuracy']:.4f} -> {new['accuracy']:.4f}")


if __name__ == "__main__":
    main()
