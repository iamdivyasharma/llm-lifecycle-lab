import math

import numpy as np
import pytest
import torch

from lifecycle.model import GPT, SIZES, GPTConfig, apply_rope, rope_cache
from lifecycle.scaling import fit_power_law, frontier, predict


def test_param_count_matches_formula():
    cfg = GPTConfig(vocab_size=1000, d_model=64, n_layers=2, n_heads=4, seq_len=32)
    m = GPT(cfg)
    total = sum(p.numel() for p in m.parameters())
    assert total - cfg.vocab_size * cfg.d_model == cfg.non_embedding_params()
    assert SIZES["S"].non_embedding_params() < SIZES["M"].non_embedding_params() < SIZES["L"].non_embedding_params()


def test_rope_preserves_norm_and_is_relative():
    cos, sin = rope_cache(16, 8, 10_000.0)
    q = torch.randn(1, 1, 16, 8)
    r = apply_rope(q, cos, sin)
    assert torch.allclose(q.norm(dim=-1), r.norm(dim=-1), atol=1e-5)
    # dot product depends only on the position difference
    a, b = torch.randn(8), torch.randn(8)
    qa = apply_rope(a.expand(1, 1, 16, 8).clone(), cos, sin)[0, 0]
    kb = apply_rope(b.expand(1, 1, 16, 8).clone(), cos, sin)[0, 0]
    assert torch.allclose(qa[5] @ kb[3], qa[9] @ kb[7], atol=1e-4)


def test_causal_and_learns():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=50, d_model=64, n_layers=2, n_heads=4, seq_len=32)
    m = GPT(cfg)
    x = torch.randint(0, 50, (2, 32))
    l1, _ = m(x)
    x2 = x.clone()
    x2[:, 20:] = (x2[:, 20:] + 1) % 50
    l2, _ = m(x2)
    assert torch.allclose(l1[:, :20], l2[:, :20], atol=1e-5)  # future tokens cannot affect the past
    _, loss0 = m(x[:, :-1], x[:, 1:])
    assert loss0.item() == pytest.approx(math.log(50), abs=0.3)  # starts near uniform
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    seq = torch.arange(32).remainder(10).repeat(4, 1)  # a repeating pattern is learnable
    for _ in range(150):
        _, loss = m(seq[:, :-1], seq[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2


def test_power_law_fit_recovers_known_curve():
    c = np.logspace(14, 18, 30)
    loss = 1.7 + 4e3 * c ** -0.25
    fit = fit_power_law(frontier(list(zip(c, loss, strict=True))))
    assert fit["alpha"] == pytest.approx(0.25, abs=0.03)
    assert predict(fit, 1e19) == pytest.approx(1.7 + 4e3 * 1e19 ** -0.25, rel=0.02)
