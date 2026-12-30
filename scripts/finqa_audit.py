"""Audit FinQA's labels: run every gold program and compare with the gold answer.

    python scripts/finqa_audit.py --out results/finreason
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from finreason.finqa import SPLITS, load
from finreason.program import ProgramError, execute
from finreason.verifier import same


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="data/finqa")
    p.add_argument("--out", type=Path, default=Path("results/finreason"))
    a = p.parse_args()
    rows, bad = [], []
    for split in SPLITS:
        exs = load(split, a.cache)
        c = Counter()
        for e in exs:
            try:
                v = execute(e.program, e.table_lists)
                ok = same(v, e.answer)
                c["match" if ok else "mismatch"] += 1
                if not ok:
                    bad.append({"split": split, "id": e.id, "program": e.program, "gold": e.answer, "executed": v})
            except ProgramError as err:
                c["error"] += 1
                bad.append({"split": split, "id": e.id, "program": e.program, "gold": e.answer, "error": str(err)})
        rows.append({"split": split, "n": len(exs), **c})
    a.out.mkdir(parents=True, exist_ok=True)
    L = ["# FinQA label audit: gold program executed vs gold answer", "",
         "| Split | Questions | Program reproduces answer | Different value | Program fails |", "| --- | --- | --- | --- | --- |"]
    for r in rows:
        L.append(f"| {r['split']} | {r['n']:,} | {r.get('match', 0):,} | {r.get('mismatch', 0):,} | {r.get('error', 0):,} |")
    (a.out / "label_audit.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (a.out / "label_audit.json").write_text(json.dumps({"summary": rows, "problems": bad}, indent=1, default=str), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
