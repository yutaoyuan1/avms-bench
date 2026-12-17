import numpy as np

from avmsbench.stats import bootstrap_ci, paired_diff_ci, win_rate, worst_frac_mean, worst10_ci


def test_bootstrap_coverage():
    rng = np.random.default_rng(0)
    hits = 0
    for r in range(200):
        x = rng.normal(1.0, 2.0, size=100)
        m, lo, hi = bootstrap_ci(x, n_boot=1000, seed=r)
        hits += lo <= 1.0 <= hi
        assert lo <= m <= hi
    assert 0.90 <= hits / 200 <= 0.99


def test_paired_diff_detects_shift():
    rng = np.random.default_rng(1)
    base = rng.normal(100, 30, size=500)
    a = base + rng.normal(-2, 1, size=500)   # a better by 2, large shared variance
    m, lo, hi = paired_diff_ci(a, base, n_boot=2000)
    assert hi < 0 and abs(m + 2) < 0.3
    m2, lo2, hi2 = paired_diff_ci(base, base)
    assert m2 == 0 and lo2 == 0 and hi2 == 0


def test_seed_average_and_tail():
    a = np.array([[1, 2, 3, 4], [3, 2, 1, 0]], float)
    b = np.array([2, 2, 2, 2], float)
    m, _, _ = paired_diff_ci(a, b, n_boot=100)
    assert m == 0
    assert worst_frac_mean(np.arange(100), 0.1) == np.mean(np.arange(90, 100))
    v, lo, hi = worst10_ci(np.arange(100), n_boot=200)
    assert lo <= v <= hi + 1e-9
    assert win_rate([1, 2, 3], [2, 2, 2]) == 0.5
