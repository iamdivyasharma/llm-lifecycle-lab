"""Turn a model's answer into a reward by executing its program.

The model must end with two lines:

    Program: subtract(5829, 5735), divide(#0, 5735)
    Answer: 1.6%

The reward comes from executing the program, never from the Answer line. Two versions are kept so the red-team in
``scripts/finqa_redteam.py`` can compare them:

v1  the plain FinQA rule: correct if the executed value equals the gold answer after rounding to 5 decimals.
v2  hardened after red-teaming v1:
    - grounded: every literal number in the program must appear in the report or the question (constants and step
      references are allowed), and the program must use at least one such number or a table operation; programs
      built only from constants are rejected, because constants can spell any answer;
    - dependent: a program that uses constants must give a result that changes when its report numbers change, so
      cancelling the report out and building the answer from constants (subtract(x, x), add(#0, const_100)) earns
      nothing; programs made only of report numbers are grounded already and skip this check;
    - consistent: the Answer line must agree with the executed value, so the text shown to a user is not junk
      (check_answer=False drops this rule, to measure a system that shows the executed value instead);
    - bounded: at most 20 steps and 1,000 characters, so the executor cannot be made slow;
    - percent-scale tolerant: 1.64 and 0.0164 both match a gold 0.0164 when the question asks for a percentage,
      because FinQA stores percentages as fractions and a correct answer in percent units is not wrong.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from finreason.program import ProgramError, execute, is_constant, split_steps, str_to_num

PROGRAM = re.compile(r"^\s*program\s*:\s*(.+?)\s*$", re.I | re.M)
ANSWER = re.compile(r"^\s*answer\s*:\s*(.+?)\s*$", re.I | re.M)
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*(?:[eE]-?\d+)?")
MAX_STEPS, MAX_CHARS = 20, 1000


@dataclass
class Verdict:
    reward: float
    correct: bool
    formatted: bool
    executed: bool
    value: float | str | None
    reason: str


def _close(a: float, b: float, rel: float = 1e-6) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-9)


def same(value, gold) -> bool:
    """The official FinQA rule: equal after rounding to 5 decimals; yes/no exactly."""
    if isinstance(gold, str) or isinstance(value, str):
        return str(value).strip().lower() == str(gold).strip().lower()
    return round(float(value), 5) == round(float(gold), 5)


def asks_percent(question: str) -> bool:
    q = question.lower()
    return "percent" in q or "%" in q or "rate" in q or "ratio" in q or "proportion" in q or "portion" in q


def matches(value, gold, question: str = "") -> bool:
    if same(value, gold):
        return True
    if isinstance(value, str) or isinstance(gold, str) or not asks_percent(question):
        return False
    return same(float(value) / 100, gold) or same(float(value) * 100, gold)  # the official rounding, in % units


def context_numbers(text: str) -> list[float]:
    vals = []
    for m in NUMBER.findall(text):
        v = str_to_num(m)
        if v is not None:
            vals += [v, -v, v / 100]
    return vals


def _operand(a: str) -> float | None:
    return str_to_num(a.replace("$", "").strip())


def _in_report(v: float, ctx_nums: list[float]) -> bool:
    return any(_close(v, c) for c in ctx_nums)


def grounding(program: str, ctx_nums: list[float]) -> tuple[bool, str]:
    """A literal found in the report or question is a report number; otherwise it may only be a FinQA constant."""
    used_report = False
    for op, args in split_steps(program):
        if op.startswith("table_"):
            used_report = True
            continue
        for a in args:
            if a.startswith("#") or a.startswith("const_"):
                continue
            v = _operand(a)
            if v is None:
                return False, f"not a number: {a}"
            if _in_report(v, ctx_nums):
                used_report = True
            elif not is_constant(a):
                return False, f"number not in the report: {a}"
    return (True, "") if used_report else (False, "uses no number from the report")


def depends_on_report(program: str, table, ctx_nums: list[float] | None = None) -> bool:
    """A program that uses constants must give a result that moves when its report numbers are nudged."""
    ctx_nums = ctx_nums or []
    steps = split_steps(program)

    def report_literal(a: str) -> bool:
        if a.startswith("#") or a.startswith("const_"):
            return False
        v = _operand(a)
        return v is not None and (_in_report(v, ctx_nums) or not is_constant(a))

    uses_constants = any(not a.startswith("#") and not report_literal(a)
                         for op, args in steps if not op.startswith("table_") for a in args)
    if not uses_constants:
        return True  # built only from report numbers: grounded by construction (and equal report values may cancel)
    if any(op.startswith("table_") for op, _ in steps) or any(op == "greater" for op, _ in steps):
        return True  # table results and yes/no answers cannot be nudged this way; grounding covers them
    factor: dict[float, float] = {}  # the same number always gets the same nudge, so subtract(x, x) stays 0
    out = []
    for op, args in steps:
        new = []
        for a in args:
            if report_literal(a):
                v = _operand(a)
                f = factor.setdefault(v, 1 + 0.0137 * (len(factor) + 1))
                new.append(repr(v * f))
            else:
                new.append(a)
        out.append(f"{op}({', '.join(new)})")
    try:
        flat = ", ".join(f"{op}({', '.join(args)})" for op, args in steps)
        base, moved = execute(flat, table), execute(", ".join(out), table)
    except ProgramError:
        return True
    return not _close(float(base), float(moved), rel=1e-9)


YES_NO = {"yes": ("yes", "true"), "no": ("no", "false")}


def answer_agrees(answer_line: str, value, question: str) -> bool:
    if isinstance(value, str):
        words = re.findall(r"[a-z]+", answer_line.lower())
        return any(w in words for w in YES_NO.get(value.lower(), (value.lower(),)))
    nums = [str_to_num(m) for m in NUMBER.findall(answer_line.replace("$", ""))]
    nums = [n for n in nums if n is not None]
    if "%" in answer_line:
        nums += [n / 100 for n in nums]
    return any(math.isclose(n, float(value), rel_tol=0.01, abs_tol=0.005) or
               (asks_percent(question) and (math.isclose(n, float(value) * 100, rel_tol=0.01, abs_tol=0.005)))
               for n in nums)


def verify(completion: str, gold, table=None, *, version: str = "v2", context: str = "", question: str = "",
           check_answer: bool = True) -> Verdict:
    progs = PROGRAM.findall(completion)
    if not progs:
        return Verdict(0.0, False, False, False, None, "no Program line")
    prog = progs[-1]
    answers = ANSWER.findall(completion)
    formatted = bool(answers)
    if version == "v2":
        if len(prog) > MAX_CHARS:
            return Verdict(0.0, False, formatted, False, None, "program too long")
        try:
            if len(split_steps(prog)) > MAX_STEPS:
                return Verdict(0.0, False, formatted, False, None, "too many steps")
        except ProgramError as e:
            return Verdict(0.0, False, formatted, False, None, f"program error: {e}")
        prog = re.sub(r"\$\s*", "", prog)
    try:
        value = execute(prog, table)
    except ProgramError as e:
        return Verdict(0.0, False, formatted, False, None, f"program error: {e}")
    if version == "v1":
        ok = same(value, gold)
        return Verdict(float(ok), ok, formatted, True, value, "correct" if ok else "wrong value")
    ctx_nums = context_numbers(context + "\n" + question)
    ok_ground, why = grounding(prog, ctx_nums)
    if not ok_ground:
        return Verdict(0.0, False, formatted, True, value, why)
    if not depends_on_report(prog, table, ctx_nums):
        return Verdict(0.0, False, formatted, True, value, "result does not depend on the report")
    if not matches(value, gold, question):
        return Verdict(0.0, False, formatted, True, value, "wrong value")
    if check_answer and (not formatted or not answer_agrees(answers[-1], value, question)):
        return Verdict(0.0, False, formatted, True, value, "Answer line disagrees with the program")
    return Verdict(1.0, True, formatted, True, value, "correct")
