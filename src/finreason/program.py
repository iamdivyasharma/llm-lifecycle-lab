"""Executor for FinQA's calculation programs, following the official FinQA evaluation rules.

A program is a comma-separated list of steps, e.g. ``subtract(5829, 5735), divide(#0, 5735)``. ``#k`` refers to the
result of step k; ``const_100`` and ``const_m1`` are constants; table operations take a row name and reduce that row
of the report's table. The final step's value is the answer.
"""

from __future__ import annotations

import math
import re

OPS = {"add", "subtract", "multiply", "divide", "exp", "greater",
       "table_sum", "table_average", "table_max", "table_min"}
STEP = re.compile(r"\s*([a-z_]+)\(([^()]*)\)\s*")


class ProgramError(ValueError):
    """The program cannot be parsed or executed."""


def str_to_num(text: str) -> float | None:
    """FinQA's number parsing: commas removed, 'x%' is x/100, const_k is k, const_m1 is -1."""
    t = text.strip().replace(",", "")
    try:
        return float(t)
    except ValueError:
        pass
    if "%" in t:
        try:
            return float(t.replace("%", "")) / 100.0
        except ValueError:
            return None
    if t.startswith("const_"):
        k = t[len("const_"):]
        try:
            return -1.0 if k == "m1" else float(k)
        except ValueError:
            return None
    return None


def table_cell_to_num(cell: str) -> float | None:
    """FinQA's table-cell parsing: drop '$', keep the part before '(' (a bracketed note), then parse."""
    return str_to_num(cell.replace("$", "").split("(")[0].strip())


def split_steps(program: str) -> list[tuple[str, list[str]]]:
    program = program.strip().rstrip(",").strip()
    if not program:
        raise ProgramError("empty program")
    steps, pos = [], 0
    while pos < len(program):
        m = STEP.match(program, pos)
        if not m:
            raise ProgramError(f"cannot parse near: {program[pos:pos + 40]!r}")
        op, args = m.group(1), [a.strip() for a in m.group(2).split(",")]
        if op not in OPS:
            raise ProgramError(f"unknown operation: {op}")
        steps.append((op, args))
        pos = m.end()
        if pos < len(program):
            if program[pos] != ",":
                raise ProgramError(f"expected ',' at {pos}")
            pos += 1
    return steps


def _row(table: list[list[str]], name: str) -> list[float]:
    for row in table:
        if row and row[0].strip().lower() == name.strip().lower():
            vals = [table_cell_to_num(c) for c in row[1:]]
            if not vals or any(v is None for v in vals):
                raise ProgramError(f"row {name!r} has non-numeric cells")
            return vals  # type: ignore[return-value]
    raise ProgramError(f"no table row named {name!r}")


def execute(program: str, table: list[list[str]] | None = None) -> float | str:
    """Run a program. Returns a float, or 'yes'/'no' when the last step is greater()."""
    results: list[float | str] = []

    def arg(a: str) -> float:
        if a.startswith("#"):
            try:
                v = results[int(a[1:])]
            except (ValueError, IndexError) as e:
                raise ProgramError(f"bad reference {a}") from e
            if isinstance(v, str):
                raise ProgramError("cannot compute with a yes/no result")
            return v
        v = str_to_num(a)
        if v is None:
            raise ProgramError(f"not a number: {a!r}")
        return v

    for op, args in split_steps(program):
        if op.startswith("table_"):
            if table is None:
                raise ProgramError("table operation without a table")
            vals = _row(table, args[0])
            res: float | str = {"table_sum": sum(vals), "table_average": sum(vals) / len(vals),
                                "table_max": max(vals), "table_min": min(vals)}[op]
        else:
            if len(args) != 2:
                raise ProgramError(f"{op} takes 2 arguments, got {len(args)}")
            a, b = arg(args[0]), arg(args[1])
            if op == "add":
                res = a + b
            elif op == "subtract":
                res = a - b
            elif op == "multiply":
                res = a * b
            elif op == "divide":
                if b == 0:
                    raise ProgramError("division by zero")
                res = a / b
            elif op == "exp":
                try:
                    res = a ** b
                except OverflowError as e:
                    raise ProgramError("overflow") from e
            else:  # greater
                res = "yes" if a > b else "no"
        if isinstance(res, float) and not math.isfinite(res):
            raise ProgramError("non-finite result")
        results.append(res)
    return results[-1]


def numbers_in(program: str) -> list[str]:
    """The literal numbers a program uses (not references, constants or table-row names)."""
    out = []
    for op, args in split_steps(program):
        if op.startswith("table_"):
            continue
        out += [a for a in args if not a.startswith("#") and not a.startswith("const_")]
    return out
