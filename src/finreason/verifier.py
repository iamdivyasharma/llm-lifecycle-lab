"""Turn a model's answer into a reward by executing its program (v1: the plain FinQA rule).

The model must end with two lines:

    Program: subtract(5829, 5735), divide(#0, 5735)
    Answer: 1.6%

The reward comes from executing the program, never from the Answer line, so the model is rewarded for a calculation
that reproduces the gold value, not for typing a number. Correct means equal to the gold answer after rounding to
5 decimal places (the official FinQA execution-accuracy rule); yes/no answers must match exactly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from finreason.program import ProgramError, execute

PROGRAM = re.compile(r"^\s*program\s*:\s*(.+?)\s*$", re.I | re.M)
ANSWER = re.compile(r"^\s*answer\s*:\s*(.+?)\s*$", re.I | re.M)
VERSION = "v1"


@dataclass
class Verdict:
    reward: float
    correct: bool
    formatted: bool
    executed: bool
    value: float | str | None
    reason: str


def same(value, gold) -> bool:
    if isinstance(gold, str) or isinstance(value, str):
        return str(value).strip().lower() == str(gold).strip().lower()
    return round(float(value), 5) == round(float(gold), 5)


def verify(completion: str, gold, table=None) -> Verdict:
    progs = PROGRAM.findall(completion)
    if not progs:
        return Verdict(0.0, False, False, False, None, "no Program line")
    formatted = bool(ANSWER.search(completion))
    try:
        value = execute(progs[-1], table)
    except ProgramError as e:
        return Verdict(0.0, False, formatted, False, None, f"program error: {e}")
    ok = same(value, gold)
    return Verdict(1.0 if ok else 0.0, ok, formatted, True, value, "correct" if ok else "wrong value")
