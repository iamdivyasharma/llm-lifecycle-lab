"""Group Relative Policy Optimization (Shao et al., 2024; used for DeepSeek-R1), written out in full.

For each prompt, sample a group of G answers, score them with the verifiable reward, and use the
group-normalised reward as the advantage: A_i = (r_i - mean(r)) / (std(r) + eps). No value network.
Loss per token (one policy update per batch of samples, so the importance ratio is 1 and the
clipped objective reduces to the policy gradient):

    L = - A_i * log pi(o_t) + beta * KL_t,   KL_t = exp(ref - logp) - (ref - logp) - 1   (k3 estimator)

averaged over each answer's tokens, then over the group. Groups where every answer gets the same
reward carry no signal (all advantages 0) and are counted: when most groups are like that, the
problems are too easy or too hard for the current model.
"""

from __future__ import annotations

import numpy as np


def group_advantages(rewards: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """rewards: (n_prompts, G) -> advantages of the same shape."""
    mean = rewards.mean(axis=1, keepdims=True)
    std = rewards.std(axis=1, keepdims=True)
    return (rewards - mean) / (std + eps)


def informative_share(rewards: np.ndarray) -> float:
    """Share of groups whose rewards are not all equal (the only ones that produce a gradient)."""
    return float((rewards.std(axis=1) > 0).mean())


def k3_kl(logp, ref_logp):
    """Per-token KL(pi || ref) estimate, always >= 0 (Schulman's k3). Works on torch tensors or numpy arrays."""
    d = ref_logp - logp
    exp = d.exp() if hasattr(d, "exp") else np.exp(d)
    return exp - d - 1
