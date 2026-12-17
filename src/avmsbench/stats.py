"""Statistics: bootstrap confidence intervals, paired differences, tail metrics."""
from __future__ import annotations

import numpy as np


def bootstrap_ci(x, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0, stat=np.mean):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    bs = stat(x[idx], axis=1) if stat in (np.mean, np.median) else np.array([stat(x[i]) for i in idx])
    return float(stat(x)), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def paired_diff_ci(a, b, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0):
    """CI of mean(a - b) with scenario-level paired resampling.  a, b: [n] per-scenario values
    (if [seeds, n], seeds are averaged per scenario first)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.ndim == 2:
        a = a.mean(0)
    if b.ndim == 2:
        b = b.mean(0)
    return bootstrap_ci(a - b, n_boot, alpha, seed)


def worst_frac_mean(x, frac: float = 0.10):
    x = np.sort(np.asarray(x, float))[::-1]
    k = max(1, int(round(frac * len(x))))
    return float(x[:k].mean())


def worst10_ci(x, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    bs = np.array([worst_frac_mean(x[i]) for i in idx])
    return worst_frac_mean(x), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def win_rate(a, b):
    """Fraction of scenarios where a < b (lower is better), ties count half."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.ndim == 2:
        a = a.mean(0)
    if b.ndim == 2:
        b = b.mean(0)
    return float(((a < b) + 0.5 * (a == b)).mean())
