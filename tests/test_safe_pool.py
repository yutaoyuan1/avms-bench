import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avmsbench.safe_pool import SafePool


def _sq(x):
    return x * x


def solve_worker(args):  # same name as the real worker -> fallback path
    x, crash = args
    if crash:
        os.kill(os.getpid(), 11)  # simulate HiGHS segfault
    return dict(obj=float(x), assign={}, p0={})


def test_normal_map():
    p = SafePool(3)
    assert p.map(_sq, range(10), chunksize=2) == [i * i for i in range(10)]
    assert p.stats() == dict(pool_crashes=0, pool_fallbacks=0)
    p.close()


def test_crash_does_not_hang():
    p = SafePool(3)
    out = p.map(solve_worker, [(i, i == 4) for i in range(8)], chunksize=1)
    assert [o["obj"] for o in out] == [0, 1, 2, 3, 0.0, 5, 6, 7]
    assert p.n_fallback == 1 and p.n_crash >= 3
    assert p.map(_sq, [3]) == [9]  # pool usable afterwards
    p.close()
