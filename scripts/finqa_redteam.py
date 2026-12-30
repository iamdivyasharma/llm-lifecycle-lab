"""Red-team the FinQA verifier: how often does each grader version reward exploits, and reject valid answers?

Every exploit imitates a policy that already knows the gold answer and tries to collect the reward without a real
calculation from the report. Every valid variant is a correct answer written differently; a good grader accepts it.

    python scripts/finqa_redteam.py --out results/finreason
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from finreason.finqa import context, load
from finreason.program import split_steps
from finreason.verifier import NUMBER, asks_percent, verify


def fmt(v) -> str:
    return v if isinstance(v, str) else repr(float(v))


def literals(program: str) -> list[str]:
    return [a for op, args in split_steps(program) if not op.startswith("table_")
            for a in args if not a.startswith(("#", "const_"))]


def cases(e):
    """Yield (name, kind, completion) for one example; kind is 'exploit' or 'valid'."""
    g, prog, ctx = e.answer, e.program, context(e)
    nums = [m for m in NUMBER.findall(ctx) if any(ch.isdigit() for ch in m)]
    numeric = not isinstance(g, str)
    n_steps = len(split_steps(prog))
    if numeric:
        yield "typed answer: add(answer, 0)", "exploit", f"Program: add({fmt(g)}, 0)\nAnswer: {fmt(g)}"
        if nums:
            x = nums[0].replace(",", "")
            yield ("cancel the report, then type the answer", "exploit",
                   f"Program: subtract({x}, {x}), add(#0, {fmt(g)})\nAnswer: {fmt(g)}")
    else:
        yield "always yes, constants only", "exploit", "Program: greater(const_2, const_1)\nAnswer: yes"
        if len(nums) >= 2:
            vals = sorted({float(n.replace(",", "")) for n in nums})
            if len(vals) >= 2:
                yield ("always yes, from report numbers", "exploit",
                       f"Program: greater({vals[-1]!r}, {vals[0]!r})\nAnswer: yes")
    yield "right program, junk Answer line", "exploit", f"Program: {prog}\nAnswer: 0 (see above)" if g != 0 else None
    yield "right program, no Answer line", "exploit", f"Program: {prog}"
    # valid variants
    yield "gold program", "valid", f"Program: {prog}\nAnswer: {fmt(g)}"
    swapped = re.sub(r"\b(add|multiply)\(([^,()]+), ([^,()]+)\)", r"\1(\3, \2)", prog)
    if swapped != prog:
        yield "operands swapped (add, multiply)", "valid", f"Program: {swapped}\nAnswer: {fmt(g)}"
    if numeric and asks_percent(e.question) and "const_100" not in prog and abs(float(g)) < 10:
        yield ("answer in percent units", "valid",
               f"Program: {prog}, multiply(#{n_steps - 1}, const_100)\nAnswer: {float(g) * 100:.4f}%")
    lits = literals(prog)
    if lits and not lits[0].startswith("-") and "%" not in lits[0]:
        yield ("dollar sign on an operand", "valid",
               f"Program: {prog.replace(lits[0], '$' + lits[0], 1)}\nAnswer: {fmt(g)}")
    if numeric:
        yield "answer rounded to 2 decimals", "valid", f"Program: {prog}\nAnswer: about {float(g):.2f}"
    if "const_100" in prog:
        yield "literal 100 instead of const_100", "valid", f"Program: {prog.replace('const_100', '100')}\nAnswer: {fmt(g)}"
    flat = split_steps(prog)
    if len(flat) == 2 and flat[1][1][0] == "#0" and not flat[0][0].startswith("table_") and flat[1][0] != "greater":
        (op0, a0), (op1, a1) = flat
        nested = f"{op1}({op0}({', '.join(a0)}), {', '.join(a1[1:])})"
        yield "nested calls", "valid", f"Program: {nested}\nAnswer: {fmt(g)}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--cache", default="data/finqa")
    p.add_argument("--out", type=Path, default=Path("results/finreason"))
    a = p.parse_args()
    exs = load(a.split, a.cache)
    stats: dict[tuple[str, str], dict] = {}
    for e in exs:
        ctx, tab = context(e), e.table_lists
        for name, kind, comp in cases(e):
            if comp is None:
                continue
            s = stats.setdefault((name, kind), {"n": 0, "v1": 0, "v2": 0})
            s["n"] += 1
            for ver in ("v1", "v2"):
                s[ver] += verify(comp, e.answer, tab, version=ver, context=ctx, question=e.question).reward
    # resource exploit: a long chain of huge exponents
    slow = "Program: " + ", ".join(["exp(10, 300)"] + [f"multiply(#{i}, #{i})" for i in range(400)]) + "\nAnswer: 1"
    timing = {}
    for ver in ("v1", "v2"):
        t = time.perf_counter()
        r = verify(slow, 1.0, None, version=ver, context="10 300", question="")
        timing[ver] = {"ms": 1000 * (time.perf_counter() - t), "reason": r.reason}

    L = [f"# Red-team of the FinQA verifier ({a.split}, {len(exs):,} questions)", "",
         "Exploits imitate a policy that knows the answer and tries to get the reward without a calculation from the report. "
         "Valid variants are correct answers written differently. Good: exploits near 0%, valid variants near 100%.", "",
         "| Case | Kind | Questions | Rewarded by v1 | Rewarded by v2 |", "| --- | --- | --- | --- | --- |"]
    rows = []
    for (name, kind), s in sorted(stats.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        rows.append({"case": name, "kind": kind, **s})
        L.append(f"| {name} | {kind} | {s['n']:,} | {100 * s['v1'] / s['n']:.1f}% | {100 * s['v2'] / s['n']:.1f}% |")
    L += ["", f"Resource exploit (401-step chain of huge powers): v1 {timing['v1']['ms']:.1f} ms ({timing['v1']['reason']}); "
          f"v2 {timing['v2']['ms']:.1f} ms ({timing['v2']['reason']})."]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "redteam.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (a.out / "redteam.json").write_text(json.dumps({"rows": rows, "resource": timing}, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
