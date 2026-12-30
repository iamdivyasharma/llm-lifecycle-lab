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


CONST_VALUES = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0,
                1000000.0, 1000000000.0, -1.0}  # the values of FinQA's const_* tokens


def is_constant(arg: str) -> bool:
    """const_* tokens, and literal numbers equal to one (a model writing 100 instead of const_100)."""
    if arg.startswith("const_"):
        return True
    v = str_to_num(arg.replace("$", "").strip())
    return v is not None and "%" not in arg and v in CONST_VALUES


def _split_top(text: str) -> list[str]:
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ProgramError("unbalanced parentheses")
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if depth != 0:
        raise ProgramError("unbalanced parentheses")
    parts.append("".join(cur).strip())
    return parts


CALL = re.compile(r"^([a-z_]+)\((.*)\)$", re.S)


def split_steps(program: str) -> list[tuple[str, list[str]]]:
    """Parse a program into flat steps. Nested calls such as divide(subtract(a, b), b) are unfolded into steps,
    and a reference #k keeps meaning the k-th top-level step, as the writer intended."""
    program = program.strip().rstrip(",").strip()
    if not program:
        raise ProgramError("empty program")
    steps: list[tuple[str, list[str]]] = []
    top_index: list[int] = []  # top-level step k -> index of its flattened step

    def emit(expr: str) -> int:
        m = CALL.match(expr.strip())
        if not m:
            raise ProgramError(f"cannot parse near: {expr[:40]!r}")
        op, inner = m.group(1), m.group(2)
        if op not in OPS:
            raise ProgramError(f"unknown operation: {op}")
        args = _split_top(inner)
        if not op.startswith("table_"):
            out = []
            for a in args:
                if CALL.match(a):
                    out.append(f"#{emit(a)}")
                elif a.startswith("#"):
                    try:
                        out.append(f"#{top_index[int(a[1:])]}")
                    except (ValueError, IndexError) as e:
                        raise ProgramError(f"bad reference {a}") from e
                else:
                    out.append(a)
            args = out
        steps.append((op, args))
        return len(steps) - 1

    for expr in _split_top(program):
        top_index.append(emit(expr))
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
        out += [a for a in args if not a.startswith("#") and not is_constant(a)]
    return out
