from pathlib import Path

import pytest

from finreason.finqa import Example, context
from finreason.program import ProgramError, execute, numbers_in, str_to_num
from finreason.verifier import verify

TABLE = [["", "2015", "2014"], ["net revenue", "$ 5,829", "$ 5,735"], ["losses", "( 12 )", "-3"], ["margin", "12%", "10%"]]


def test_numbers_follow_finqa_rules():
    assert str_to_num("1,234.5") == 1234.5
    assert str_to_num("12%") == pytest.approx(0.12)
    assert str_to_num("const_100") == 100 and str_to_num("const_m1") == -1
    assert str_to_num("abc") is None


def test_steps_references_and_table_ops():
    assert execute("subtract(5829, 5735), divide(#0, 5735)") == pytest.approx(94 / 5735)
    assert execute("multiply(0.5, const_100)") == 50
    assert execute("greater(3, 2)") == "yes" and execute("greater(1, 2)") == "no"
    assert execute("table_average(net revenue, none)", TABLE) == pytest.approx((5829 + 5735) / 2)
    assert execute("table_max(margin, none)", TABLE) == pytest.approx(0.12)


@pytest.mark.parametrize("bad", ["", "foo(1, 2)", "add(1)", "divide(1, 0)", "add(#3, 1)", "add(1, 2) subtract(3, 1)",
                                 "table_sum(no such row, none)", "exp(10, 1000)", "add(x, 1)"])
def test_bad_programs_raise(bad):
    with pytest.raises(ProgramError):
        execute(bad, TABLE)


def test_numbers_in_ignores_references_and_constants():
    assert numbers_in("subtract(5829, 5735), divide(#0, const_100), table_max(margin, none)") == ["5829", "5735"]


def test_verifier_rewards_the_executed_program_not_the_answer_line():
    good = "The change is revenue 2015 minus 2014.\nProgram: subtract(5829, 5735)\nAnswer: 94"
    lying = "Program: subtract(5829, 5700)\nAnswer: 94"
    v, w = verify(good, 94.0), verify(lying, 94.0)
    assert v.correct and v.reward == 1.0 and v.formatted
    assert not w.correct and w.reward == 0.0 and w.reason == "wrong value"
    assert verify("Answer: 94", 94.0).reason == "no Program line"
    assert verify("Program: greater(5, 3)\nAnswer: yes", "yes").correct
    assert verify("Program: divide(1, 0)\nAnswer: 0", 0.0).reason.startswith("program error")


def test_context_renders_text_and_table():
    ex = Example("x", "q?", ("Revenue rose .", "."), ("End .",), tuple(tuple(r) for r in TABLE), "add(1, 2)", 3.0)
    c = context(ex)
    assert c.startswith("Revenue rose .") and "net revenue | $ 5,829 | $ 5,735" in c and c.endswith("End .")


DATA = Path("data/finqa/test.json")


@pytest.mark.skipif(not DATA.exists(), reason="FinQA not downloaded (python scripts/finqa_audit.py downloads it)")
def test_gold_programs_reproduce_gold_answers_on_test():
    from finreason.finqa import load
    from finreason.verifier import same

    exs = load("test", path=DATA)
    assert len(exs) == 1147
    assert all(same(execute(e.program, e.table_lists), e.answer) for e in exs)
