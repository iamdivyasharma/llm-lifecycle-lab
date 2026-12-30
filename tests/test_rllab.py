import numpy as np
import pytest
import torch

from rllab.data import sft_target
from rllab.grpo import group_advantages, informative_share, k3_kl
from rllab.pairs import dpo_set, rft_set, solve_rates
from rllab.reward import extract, gold_answer, is_correct, reward


def test_reward_rules():
    assert gold_answer("She has 3 + 4 = <<3+4=7>>7 apples.\n#### 1,250") == 1250
    assert extract("so 12 left.\nAnswer: $1,250") == (1250.0, True)
    assert extract("the total is 42") == (42.0, False)
    assert reward("Answer: 42", 42) == 1.0 and reward("it is 42", 42) == 0.5 and reward("Answer: 41", 42) == 0.0
    assert is_correct("Answer: 0.5", 0.5) and not is_correct("no number", 3)


def test_sft_target_format():
    t = sft_target("Half of 48 is 48/2 = <<48/2=24>>24.\n#### 24")
    assert t.endswith("Answer: 24") and "<<" not in t


def test_grpo_advantages_and_kl():
    r = np.array([[1, 0, 0, 1], [1, 1, 1, 1], [0, 0, 0, 0]], float)
    a = group_advantages(r)
    assert np.allclose(a[0], [1, -1, -1, 1], atol=1e-3) and np.allclose(a[1:], 0)
    assert informative_share(r) == pytest.approx(1 / 3)
    lp, ref = torch.tensor([-1.0, -2.0]), torch.tensor([-1.0, -1.5])
    kl = k3_kl(lp, ref)
    assert kl[0].item() == pytest.approx(0.0, abs=1e-6) and kl[1].item() > 0


def test_pairs():
    s = [{"i": 0, "question": "q", "text": "Answer: 1", "correct": True, "format": True},
         {"i": 0, "question": "q", "text": "Answer: 2", "correct": False, "format": True},
         {"i": 1, "question": "p", "text": "Answer: 5", "correct": True, "format": True},
         {"i": 1, "question": "p", "text": "Answer: 5", "correct": True, "format": True}]
    assert len(rft_set(s)) == 2  # duplicate correct sample kept once
    d = dpo_set(s)
    assert len(d) == 1 and d[0]["chosen"] == "Answer: 1" and d[0]["rejected"] == "Answer: 2"
    assert solve_rates(s) == {0: 0.5, 1: 1.0}
