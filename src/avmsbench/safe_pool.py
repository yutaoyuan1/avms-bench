"""Crash-tolerant replacement for multiprocessing.Pool (map/close only).

Why: on 2026-12-12 05:56 a HiGHS worker segfaulted inside scipy.optimize.milp
(kernel log: segfault in highspy _core). multiprocessing.Pool silently loses the
task and the parent waits forever (r3_test_s3 hung 3.8 h). This wrapper uses
ProcessPoolExecutor, which raises BrokenProcessPool instead of hanging.

Policy on a crash (results are unchanged when no worker crashes):
  1. rebuild the pool and retry the whole map once;
  2. if it breaks again, run the tasks one per call, each retried once in a fresh pool;
  3. a task that crashes twice gets the same result the code already uses when the
     solver returns no solution (obj 0, empty plan) -- see milp.build_and_solve.
Every crash is counted (self.n_crash, self.n_fallback) and printed to stderr.
"""
from __future__ import annotations

import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool


def _fallback(fn, task):
    name = getattr(fn, "__name__", "")
    if name == "solve_worker":
        return dict(status=-99, solve_s=0.0, obj=0.0, n_var=0, n_bin=0, assign={}, p0={})
    if name == "value_worker":
        return [0.0 for _ in task[1]]
    raise RuntimeError(f"SafePool: worker crashed twice on a task of {name!r}, no fallback defined")


class SafePool:
    def __init__(self, workers: int):
        self.workers = workers
        self.ctx = mp.get_context("fork")
        self.ex = self._new()
        self.n_crash = 0
        self.n_fallback = 0

    def _new(self):
        return ProcessPoolExecutor(self.workers, mp_context=self.ctx)

    def _reset(self, why):
        self.n_crash += 1
        print(f"[SafePool] worker crash #{self.n_crash} ({why}); rebuilding pool", file=sys.stderr, flush=True)
        try:
            self.ex.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        self.ex = self._new()

    def map(self, fn, tasks, chunksize=1):
        tasks = list(tasks)
        for _ in range(2):
            try:
                return list(self.ex.map(fn, tasks, chunksize=max(1, chunksize)))
            except BrokenProcessPool as e:
                self._reset(f"map of {len(tasks)} tasks: {e}")
        out = []
        for t in tasks:
            for k in range(2):
                try:
                    out.append(self.ex.submit(fn, t).result())
                    break
                except BrokenProcessPool as e:
                    self._reset(f"single task: {e}")
            else:
                self.n_fallback += 1
                print(f"[SafePool] task fell back to no-solution result (#{self.n_fallback})", file=sys.stderr, flush=True)
                out.append(_fallback(fn, t))
        return out

    def close(self):
        self.ex.shutdown(wait=True)

    def stats(self):
        return dict(pool_crashes=self.n_crash, pool_fallbacks=self.n_fallback)
