"""A single-turn RL environment over FinQA: one question in, one completion out, a verified reward back."""

from __future__ import annotations

import random
from dataclasses import dataclass

from finreason.finqa import Example, context
from finreason.verifier import Verdict, verify

SYSTEM = (
    "You answer numerical questions about a company's financial report. Use only numbers from the report. "
    "Think briefly, then end with exactly two lines:\n"
    "Program: <calculation using add, subtract, multiply, divide, exp, greater, table_sum, table_average, "
    "table_max, table_min; #0 refers to step 0's result; constants like const_100>\n"
    "Answer: <the result>"
)
EXAMPLE_PROGRAM = "Program: subtract(5829, 5735), divide(#0, 5735)"


def messages(ex: Example) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{context(ex)}\n\nQuestion: {ex.question}"}]


@dataclass
class FinQAEnv:
    examples: list[Example]
    seed: int = 0
    exclude_yes_no: bool = False  # for RL training: a policy can farm yes/no questions by always answering yes

    def __post_init__(self):
        if self.exclude_yes_no:
            self.examples = [e for e in self.examples if not isinstance(e.answer, str)]
        self._rng = random.Random(self.seed)
        self._by_id = {e.id: e for e in self.examples}

    def sample(self, n: int) -> list[Example]:
        return self._rng.sample(self.examples, min(n, len(self.examples)))

    def prompt(self, ex: Example) -> list[dict]:
        return messages(ex)

    def score(self, ex_id: str, completion: str) -> Verdict:
        ex = self._by_id[ex_id]
        return verify(completion, ex.answer, ex.table_lists, context=context(ex), question=ex.question)
