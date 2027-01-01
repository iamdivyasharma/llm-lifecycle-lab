"""TAT-QA (Zhu et al., ACL 2021) as an out-of-distribution test for models trained on FinQA.

Source: https://github.com/NExTplusplus/TAT-QA, licence CC BY 4.0. Downloaded on first use, not stored here.
Different companies' annual reports from FinQA's, different annotators and question style. Only the 718 dev
questions with answer_type "arithmetic" are used: those are the ones a calculation program can answer
(span and count questions are text extraction, outside what the FinQA-trained model does).

Scoring keeps verifier v2's hardening (the program must run and use numbers from the report), and adapts the match
to TAT-QA's conventions: gold answers are rounded to 2 decimals, and percentages are written in percent (-22.22),
while FinQA-style programs give fractions (-0.2222).
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

from finreason.finqa import Example, context
from finreason.verifier import verify

URL = "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/dataset_raw/tatqa_dataset_{split}.json"


def load(split: str = "dev", cache: str | Path = "data/tatqa") -> list[tuple[Example, str]]:
    """(example, scale) for every arithmetic question; scale is TAT-QA's unit label ('percent', 'million', ...)."""
    path = Path(cache) / f"tatqa_dataset_{split}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL.format(split=split), path)
    out = []
    for doc in json.loads(path.read_text(encoding="utf-8")):
        paras = tuple(p["text"] for p in sorted(doc["paragraphs"], key=lambda p: p["order"]))
        table = tuple(tuple(str(c) for c in row) for row in doc["table"]["table"])
        for q in doc["questions"]:
            if q["answer_type"] != "arithmetic" or not isinstance(q["answer"], (int, float)):
                continue
            ex = Example(id=q["uid"], question=q["question"].strip(), pre_text=paras, post_text=(), table=table,
                         program=q.get("derivation", ""), answer=float(q["answer"]))
            out.append((ex, q.get("scale", "")))
    return out


def _decimals(x: float) -> int:
    s = repr(float(x))
    return min(4, len(s.split(".")[1].rstrip("0"))) if "." in s else 0


def tat_match(value: float, gold: float, scale: str) -> bool:
    """Equal at the gold answer's own precision; for percent questions a fraction counts after x100."""
    tol = 0.5 * 10 ** -_decimals(gold) + 1e-9
    cands = [value, value * 100] if scale == "percent" else [value]
    return any(abs(c - gold) <= tol for c in cands)


_THOUSANDS = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)")


def strip_thousands(completion: str) -> str:
    """Remove thousands separators inside the Program line only (73,260 -> 73260).

    TAT-QA tables write numbers with separators and FinQA's never do, so FinQA-trained models copy them into
    subtract(73,260, 57,768), which the program language reads as four arguments. Found by error analysis of
    the TAT-QA results, so it is reported as a separate, post-hoc number next to the strict score; a deployed
    system would apply it before executing, like the calculator itself.
    """
    out = []
    for ln in completion.splitlines():
        if ln.strip().lower().startswith("program:"):
            ln = _THOUSANDS.sub(lambda m: m.group(0).replace(",", ""), ln)
        out.append(ln)
    return "\n".join(out)


def score(ex: Example, scale: str, completion: str) -> dict:
    ctx = context(ex)
    v = verify(completion, ex.answer, ex.table_lists, context=ctx, question=ex.question, check_answer=False)
    ok = v.executed and v.reason in ("correct", "wrong value") and isinstance(v.value, (int, float))
    executed = bool(ok and tat_match(float(v.value), float(ex.answer), scale))
    strict = False
    if executed:  # the typed Answer line must agree with the program's own value (verifier v2's consistency rule)
        strict = verify(completion, v.value, ex.table_lists, context=ctx, question=ex.question).reward == 1.0
    reason = ("correct" if strict else "Answer line disagrees with the program") if executed else (v.reason if not ok else "wrong value")
    return {"reward": float(strict), "correct_executed": executed, "reason": reason}
