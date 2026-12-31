"""Prompts, scoring and summaries for evaluating models on the FinQA environment (no GPU code here)."""

from __future__ import annotations

import math
from collections import Counter

from finreason.env import SYSTEM
from finreason.finqa import Example, context
from finreason.verifier import verify

# Three fixed worked examples from the train split (short reports, three common calculation types).
SHOTS = {
    "BKNG/2018/page_34.pdf-2": ("Growth is the 2016 value minus the 2015 value, divided by the 2015 value.",
                                "subtract(133.19, 122.81), divide(#0, 122.81)", "8.45%"),
    "AON/2007/page_185.pdf-1": ("The change is the 2009 payment minus the 2008 payment.",
                                "subtract(275, 317)", "-42"),
    "AWK/2018/page_150.pdf-3": ("Average the income tax benefit realized row of the table across the three years.",
                                "table_average(income tax benefit realized, none)", "3.67"),
}


def shots_from(train: list[Example]) -> list[tuple[Example, str]]:
    by_id = {e.id: e for e in train}
    out = []
    for i, (why, prog, ans) in SHOTS.items():
        out.append((by_id[i], f"{why}\nProgram: {prog}\nAnswer: {ans}"))
    return out


def user_text(ex: Example) -> str:
    return f"{context(ex)}\n\nQuestion: {ex.question}"


def chat_messages(ex: Example, shots: list[tuple[Example, str]]) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}]
    for s, completion in shots:
        msgs += [{"role": "user", "content": user_text(s)}, {"role": "assistant", "content": completion}]
    return [*msgs, {"role": "user", "content": user_text(ex)}]


def text_prompt(ex: Example, shots: list[tuple[Example, str]]) -> str:
    """For base models without a chat template: the same content as plain text."""
    parts = [SYSTEM, ""]
    for s, completion in shots:
        parts += [f"### Report and question\n{user_text(s)}", f"### Answer\n{completion}", ""]
    parts += [f"### Report and question\n{user_text(ex)}", "### Answer\n"]
    return "\n".join(parts)


def score(ex: Example, completion: str) -> dict:
    v2 = verify(completion, ex.answer, ex.table_lists, version="v2", context=context(ex), question=ex.question)
    v1 = verify(completion, ex.answer, ex.table_lists, version="v1")
    ex_ans = verify(completion, ex.answer, ex.table_lists, version="v2", context=context(ex), question=ex.question,
                    check_answer=False)
    return {"reward": v2.reward, "correct_v1": v1.correct, "correct_executed": ex_ans.correct,
            "has_program": v2.reason != "no Program line",
            "formatted": v2.formatted, "reason": v2.reason}


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples with c correct (Chen et al., 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def summarize(records: list[dict], k: int = 8) -> dict:
    """records: one per question, with 'scores' (list of score dicts, first = greedy or sample 0) and 'yes_no'."""
    def acc(rs):
        return sum(r["scores"][0]["reward"] for r in rs) / len(rs) if rs else float("nan")
    numeric = [r for r in records if not r["yes_no"]]
    n_s = len(records[0]["scores"]) if records else 0
    out = {
        "questions": len(records), "samples_per_question": n_s,
        "accuracy": acc(records), "accuracy_numeric": acc(numeric),
        "accuracy_plain_finqa_rule": sum(r["scores"][0]["correct_v1"] for r in records) / max(len(records), 1),
        "accuracy_executed_answer": sum(r["scores"][0].get("correct_executed", False) for r in records) / max(len(records), 1),
        "program_line_rate": sum(r["scores"][0]["has_program"] for r in records) / max(len(records), 1),
        "reasons": dict(Counter(r["scores"][0]["reason"] for r in records).most_common()),
    }
    if n_s >= k:
        out[f"pass@{k}"] = sum(pass_at_k(n_s, sum(s["reward"] for s in r["scores"]), k) for r in numeric) / max(len(numeric), 1)
        out["mean_sample_accuracy"] = sum(sum(s["reward"] for s in r["scores"]) / n_s for r in numeric) / max(len(numeric), 1)
        out["informative_share"] = sum(0 < sum(s["reward"] for s in r["scores"]) < n_s for r in numeric) / max(len(numeric), 1)
    return out
