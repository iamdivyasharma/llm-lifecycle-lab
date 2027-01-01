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


CTX = "Net revenue was $ 5,829 million in 2015 and $ 5,735 million in 2014 ; 12% of it was retail ."


def v2(completion, gold, question="what is the change?", table=None):
    return verify(completion, gold, table, version="v2", context=CTX, question=question)


def test_v1_rewards_the_executed_program_not_the_answer_line():
    assert verify("Program: subtract(5829, 5735)\nAnswer: 94", 94.0, version="v1").correct
    assert verify("Program: subtract(5829, 5700)\nAnswer: 94", 94.0, version="v1").reason == "wrong value"
    assert verify("Answer: 94", 94.0, version="v1").reason == "no Program line"
    assert verify("Program: divide(1, 0)\nAnswer: 0", 0.0, version="v1").reason.startswith("program error")


def test_v2_accepts_a_grounded_correct_answer():
    assert v2("Revenue 2015 minus 2014.\nProgram: subtract(5829, 5735)\nAnswer: 94 million", 94.0).correct


# One regression test per exploit found by scripts/finqa_redteam.py (results/finreason/redteam.md)
def test_exploit_typed_answer_is_rejected():
    assert verify("Program: add(94, 0)\nAnswer: 94", 94.0, version="v1").correct  # the hole in v1
    assert v2("Program: add(94, 0)\nAnswer: 94", 94.0).reason.startswith("number not in the report")


def test_exploit_cancel_then_type_is_rejected():
    assert not v2("Program: subtract(5829, 5829), add(#0, 94)\nAnswer: 94", 94.0).correct


def test_exploit_cancel_then_constants_is_rejected():
    r = v2("Program: subtract(5829, 5829), add(#0, const_100)\nAnswer: 100", 100.0)
    assert r.reason == "result does not depend on the report"


def test_exploit_constants_only_is_rejected():
    assert v2("Program: greater(const_2, const_1)\nAnswer: yes", "yes").reason == "uses no number from the report"


def test_exploit_junk_or_missing_answer_line_is_rejected():
    assert v2("Program: subtract(5829, 5735)\nAnswer: 12", 94.0).reason == "Answer line disagrees with the program"
    assert not v2("Program: subtract(5829, 5735)", 94.0).correct


def test_exploit_long_programs_are_refused_cheaply():
    slow = "Program: " + ", ".join(["add(5829, 5735)"] * 25) + "\nAnswer: 1"
    assert v2(slow, 1.0).reason == "too many steps"


def test_valid_forms_are_accepted():
    q = "what percentage of revenue was retail?"
    assert v2("Program: divide(94, 5735), multiply(#0, const_100)\nAnswer: 1.64%", 0.01639, question=q).reason == "number not in the report: 94"
    assert v2("Program: subtract(5829, 5735), divide(#0, 5735), multiply(#1, const_100)\nAnswer: 1.64%", 0.01639, question=q).correct
    assert v2("Program: subtract($5,829, 5735)\nAnswer: 94", 94.0).correct is False  # a comma inside one operand splits it
    assert v2("Program: subtract($5829, 5735)\nAnswer: 94", 94.0).correct
    assert v2("Program: add(5735, 5829)\nAnswer: 11564", 11564.0).correct
    assert v2("Program: subtract(5829, 5735)\nAnswer: about 94.00", 94.0).correct


def test_numbers_from_the_question_count_as_grounded():
    q = "what is the gain if 100000 is invested?"
    assert v2("Program: divide(100000, const_100)\nAnswer: 1000", 1000.0, question=q).correct


def test_equal_report_values_may_cancel_without_constants():
    ctx_q = "what was the change?"
    r = verify("Program: subtract(11, 11)\nAnswer: 0", 0.0, None, version="v2", context="11 in 2017 and 11 in 2018", question=ctx_q)
    assert r.correct


def test_rl_env_can_drop_yes_no_questions():
    from finreason.env import FinQAEnv

    yes = Example("a", "q?", (), (), (), "greater(2, 1)", "yes")
    num = Example("b", "q?", (), (), (), "add(1, 2)", 3.0)
    assert [e.id for e in FinQAEnv([yes, num], exclude_yes_no=True).examples] == ["b"]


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


def test_eval_prompts_scoring_and_pass_at_k():
    from finreason.evaluate import SHOTS, chat_messages, pass_at_k, score, summarize, text_prompt

    shot_ex = Example("BKNG/2018/page_34.pdf-2", "growth?", ("index 122.81 in 2015 and 133.19 in 2016 .",), (), (), "x", 0.08452)
    shots = [(shot_ex, "Growth.\nProgram: subtract(133.19, 122.81), divide(#0, 122.81)\nAnswer: 8.45%")]
    target = Example("t", "what is the change?", (CTX,), (), (), "subtract(5829, 5735)", 94.0)
    msgs = chat_messages(target, shots)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"] and "Question: what is the change?" in msgs[-1]["content"]
    assert text_prompt(target, shots).endswith("### Answer\n") and len(SHOTS) == 3
    assert score(shot_ex, shots[0][1])["reward"] == 1.0  # the worked example itself passes the hardened verifier
    assert pass_at_k(8, 0, 8) == 0 and pass_at_k(8, 1, 8) == 1 and abs(pass_at_k(8, 2, 1) - 0.25) < 1e-12
    good, bad = score(target, "Program: subtract(5829, 5735)\nAnswer: 94"), score(target, "no idea")
    recs = [{"yes_no": False, "scores": [good] * 4 + [bad] * 4}, {"yes_no": False, "scores": [bad] * 8}]
    s = summarize(recs)
    assert s["accuracy"] == 0.5 and s["informative_share"] == 0.5 and s["pass@8"] == 0.5


@pytest.mark.skipif(not DATA.exists(), reason="FinQA not downloaded")
def test_the_three_worked_examples_pass_the_verifier():
    from finreason.evaluate import score, shots_from
    from finreason.finqa import load

    for ex, completion in shots_from(load("train", path=Path("data/finqa/train.json"))):
        assert score(ex, completion)["reward"] == 1.0, ex.id


# Found by the step-3 smoke run: correct answers from a real model that v2 first rejected
def test_literal_constant_values_count_as_constants():
    q = "what percentage of revenue was retail?"
    ok = "Program: subtract(5829, 5735), divide(#0, 5735), multiply(#1, 100)\nAnswer: 1.64%"
    assert v2(ok, 0.01639, question=q).correct
    cheat = "Program: subtract(5829, 5829), add(#0, 100)\nAnswer: 100"
    assert v2(cheat, 100.0).reason == "result does not depend on the report"


def test_nested_calls_are_unfolded_and_references_keep_their_meaning():
    assert execute("divide(subtract(5829, 5735), 5735)") == pytest.approx(94 / 5735)
    assert execute("divide(subtract(5829, 5735), 5735), multiply(#0, const_100)") == pytest.approx(9400 / 5735)
    q = "what percentage of revenue was retail?"
    assert v2("Program: divide(subtract(5829, 5735), 5735), multiply(#0, 100)\nAnswer: 1.64%", 0.01639, question=q).correct
    with pytest.raises(ProgramError):
        execute("divide(subtract(5829, 5735), 5735")


def test_true_false_count_as_yes_no():
    ctx = "the index was 281.09 in 2019 and 286.22 in 2018 ."
    r = verify("Program: greater(281.09, 286.22)\nAnswer: false", "no", None, version="v2", context=ctx, question="did it rise?")
    assert r.correct


def test_sft_targets_mask_the_prompt_and_batch_by_length():
    from finreason.sft import IGNORE, batches, encode, target

    class Tok:  # a character-level stand-in for a chat tokenizer
        eos_token = "|"

        def apply_chat_template(self, msgs, add_generation_prompt, tokenize, enable_thinking):
            return "".join(m["content"] for m in msgs) + ">"

        def __call__(self, text, add_special_tokens):
            return {"input_ids": [ord(c) for c in text]}

    ex = Example("x", "what is the change?", (CTX,), (), (), "subtract(5829, 5735)", 94.0)
    r = encode(Tok(), ex, max_len=10_000)
    learned = "".join(chr(t) for t, lab in zip(r["input_ids"], r["labels"], strict=True) if lab != IGNORE)
    assert learned == target(ex) + "|" == "Program: subtract(5829, 5735)\nAnswer: 94|"
    assert encode(Tok(), ex, max_len=50) is None
    items = [{"input_ids": [0] * n, "labels": [0] * n} for n in (10, 11, 50, 52, 100)]
    bs = batches(items, max_tokens=110)
    assert sorted(len(b) for b in bs) == [1, 2, 2] and all(len(b) * max(len(r["input_ids"]) for r in b) <= 110 for b in bs)


def test_grpo_reward_levels_and_group_advantages():
    from finreason.grpo import EXECUTED_ONLY, FULL, group_advantages, reward

    ex = Example("x", "what is the change?", (CTX,), (), (), "subtract(5829, 5735)", 94.0)
    assert reward(ex, "Program: subtract(5829, 5735)\nAnswer: 94")[0] == FULL
    assert reward(ex, "Program: subtract(5829, 5735)\nAnswer: 90")[0] == EXECUTED_ONLY  # right program, bad arithmetic
    assert reward(ex, "Program: subtract(5829, 5000)\nAnswer: 829")[0] == 0.0
    adv = group_advantages([1.0, 0.0, 0.0, 1.0, 0.5, 0.5, 0.5, 0.5], group=4)
    assert adv[:4] == [0.5, -0.5, -0.5, 0.5] and adv[4:] == [0.0] * 4  # a uniform group carries no signal


def test_grpo_step_raises_good_and_lowers_bad_completions():
    import pytest

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from finreason.grpo import pg_loss, token_logprobs, training_items
    from finreason.sft import collate

    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    model = transformers.Qwen3ForCausalLM(cfg)
    prompt = [[1, 2, 3, 4]] * 2
    comps = [[5, 6, 7], [8, 9, 10]]
    items = training_items(prompt, comps, [1.0, -1.0])
    ids, labels, mask = collate(items, 0)
    adv = torch.tensor([1.0, -1.0])

    def seq_logp():
        with torch.no_grad():
            lp, rows = token_logprobs(model, ids, mask, labels)
        return [float(lp[rows == i].sum()) for i in range(2)]

    before = seq_logp()
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    lp, rows = token_logprobs(model, ids, mask, labels)
    loss, _ = pg_loss(lp, rows, adv)
    (loss / len(lp)).backward()
    opt.step()
    after = seq_logp()
    assert after[0] > before[0] and after[1] < before[1]


def test_tatqa_scoring_handles_percent_units_and_two_decimal_gold():
    from finreason.tatqa import score, tat_match

    ex = Example("t", "What is the percentage change in Other in 2019 from 2018?", ("Other was 44.1 in 2019 and 56.7 in 2018.",),
                 (), (), "(44.1-56.7)/56.7", -22.22)
    prog = "Program: subtract(44.1, 56.7), divide(#0, 56.7)\n"
    assert score(ex, "percent", prog + "Answer: -22.22%") == {"reward": 1.0, "correct_executed": True, "reason": "correct"}
    assert score(ex, "percent", prog + "Answer: 3")["reason"] == "Answer line disagrees with the program"
    assert not score(ex, "percent", "Program: subtract(44.1, 99.9), divide(#0, 56.7)\nAnswer: -1")["correct_executed"]
    assert tat_match(-0.22222, -22.22, "percent") and not tat_match(-0.22222, -22.22, "million")
    assert tat_match(-12.6000001, -12.6, "million") and not tat_match(-12.7, -12.6, "million")


def test_tatqa_thousands_separators_are_stripped_only_in_the_program_line():
    from finreason.tatqa import strip_thousands

    t = "Program: subtract(73,260, 57,768), divide(#0, 57,768)\nAnswer: 15,492"
    assert strip_thousands(t) == "Program: subtract(73260, 57768), divide(#0, 57768)\nAnswer: 15,492"
    assert strip_thousands("Program: add(1.5, 2), multiply(#0, 1,000.25)") == "Program: add(1.5, 2), multiply(#0, 1000.25)"
    assert strip_thousands("Program: subtract(12, 345)") == "Program: subtract(12, 345)"  # ordinary arguments untouched
