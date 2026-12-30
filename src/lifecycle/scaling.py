"""Scaling-law fit on the small models' training curves.

Training compute C ~= 6 * N * D FLOPs (N = non-embedding parameters, D = tokens; Kaplan et al., 2020).
Each model logs validation loss at several points, giving (C, loss) pairs. The compute-efficient
frontier (the lowest loss reached at each compute level, across sizes) is fitted with a saturating
power law  L(C) = E + A * C^(-alpha)  (the form used by Hoffmann et al., 2022), by grid search over E
and a log-log linear fit for A and alpha. Answers: does loss fall predictably with compute, and which
size was compute-efficient at our budget?
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np


def flops(n_params: int, tokens: float) -> float:
    return 6.0 * n_params * tokens


def frontier(points: list[tuple[float, float]], bins: int = 12) -> list[tuple[float, float]]:
    """Lowest loss per log-spaced compute bin."""
    c = np.array([p[0] for p in points])
    loss = np.array([p[1] for p in points])
    edges = np.logspace(np.log10(c.min()), np.log10(c.max()), bins + 1)
    out = []
    for lo, hi in pairwise(edges):
        m = (c >= lo) & (c <= hi)
        if m.any():
            i = np.argmin(np.where(m, loss, np.inf))
            out.append((float(c[i]), float(loss[i])))
    return out


def fit_power_law(points: list[tuple[float, float]]) -> dict[str, float]:
    c = np.array([p[0] for p in points])
    loss = np.array([p[1] for p in points])
    best = None
    for e in np.linspace(0, loss.min() * 0.99, 200):
        y = np.log(loss - e)
        slope, intercept = np.polyfit(np.log(c), y, 1)
        pred = e + np.exp(intercept) * c ** slope
        err = float(np.mean((pred - loss) ** 2))
        if best is None or err < best["mse"]:
            best = {"E": float(e), "A": float(np.exp(intercept)), "alpha": float(-slope), "mse": err}
    return best


def predict(fit: dict[str, float], c: float) -> float:
    return fit["E"] + fit["A"] * c ** (-fit["alpha"])
