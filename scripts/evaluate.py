"""Evaluate a baseline on a fixed scenario split; writes the per-scenario results (npz) and one registry row.

  python scripts/evaluate.py --method milp_stale --system ieee33_siouxfalls --split test --n 5
  python scripts/evaluate.py --method gru_milp_ev --seed 0 --system ieee33_siouxfalls --split test

Methods: greedy, milp_stale, milp_full (full-information bound), gru_milp, gru_milp_ev, mappo, noop.
--ckpt defaults to the shipped checkpoint of the seed (checkpoints/<system>/<method family>_s<seed>.pt).
Settings (--setting): default, e6_no_dark, e6_no_odd, e6_no_comm, e6_human, e6_all_off, drop<p>_delay<k>,
pmax<kW>, stall<p>, ttmult<x>; fleet with --fleet.
Output: <out>/raw/<exp_id>.npz and a line in <out>/registry.jsonl (same format as the shipped reference registries).
"""
import argparse
import json
import os
import time
from pathlib import Path

from _setup import setup, system_arg

ROOT = setup(system_arg())

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(4)

METHODS = ["greedy", "milp_stale", "milp_full", "gru_milp", "gru_milp_ev", "mappo", "noop"]


def default_ckpt(method, system, seed):
    if method in ("gru_milp", "gru_milp_ev"):
        return ROOT / "checkpoints" / system / f"gru_s{seed}.pt"
    if method == "mappo":
        return ROOT / "checkpoints" / system / f"mappo_s{seed}.pt"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--system", default="ieee33_siouxfalls", choices=["ieee33_siouxfalls", "ieee69_ema"])
    ap.add_argument("--split", default="test", choices=["val", "test", "shift"])
    ap.add_argument("--setting", default="default")
    ap.add_argument("--fleet", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=None, help="only the first n scenarios")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1), help="MILP worker processes")
    ap.add_argument("--time_limit", type=float, default=10.0, help="MILP time limit per solve (s)")
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--device", default=None)
    ap.add_argument("--opts", default="{}", help="json dict of method options")
    ap.add_argument("--record_opts", default="{}", help="json dict stored in the registry row's opts only "
                    "(bookkeeping such as the training-data fraction of a checkpoint)")
    ap.add_argument("--out", default="results/runs", help="output folder (registry.jsonl and raw/)")
    ap.add_argument("--exp_id", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    os.environ["AVMSBENCH_RAW_DIR"] = str(out / "raw")
    os.environ["AVMSBENCH_REGISTRY"] = str(out / "registry.jsonl")
    from avmsbench import evaluate as E
    from avmsbench.policies import make_policy

    opts = json.loads(a.opts)
    is_milp = a.method.startswith("milp") or a.method.startswith("gru_milp")
    dev = a.device or ("cpu" if is_milp or not torch.cuda.is_available() else "cuda")
    ckpt = a.ckpt or default_ckpt(a.method, a.system, a.seed)
    if ckpt is not None:
        ckpt = str(ckpt if Path(ckpt).is_absolute() else ROOT / ckpt)
    env, scen_kw = E.make_env(a.setting, dev)
    sc = E.load_split(a.split)
    scen_kw.setdefault("n_veh", a.fleet)
    sc = E.apply_scen_overrides(sc, scen_kw, a.fleet)
    if a.n:
        sc = {k: v[: a.n] for k, v in sc.items()}
    pool = None
    if is_milp and a.workers > 1:
        from avmsbench.safe_pool import SafePool as Pool
        pool = Pool(a.workers)
    pol = make_policy(a.method, env, ckpt=ckpt, pool=pool, time_limit=a.time_limit, seed=a.seed, **opts)
    t0 = time.time()
    res = E.rollout(env, pol, sc, batch=a.batch)
    wall = time.time() - t0
    solve = getattr(pol, "solve_times", None)
    summ = E.summarize(res, extra_latency=solve if solve else None)
    summ["wall_s"] = wall
    if solve:
        res["solve_s"] = np.array(solve)
    if pool is not None and hasattr(pool, "stats"):
        summ.update(pool.stats())
    exp_id = a.exp_id or f"{a.method}_{a.system}_{a.split}_{a.setting}_f{a.fleet}_s{a.seed}" + (f"_n{a.n}" if a.n else "")
    ck = None
    if ckpt is not None:
        ck = Path(ckpt).resolve()
        ck = str(ck.relative_to(ROOT)) if ck.is_relative_to(ROOT) else ck.name
    E.save_and_register(exp_id, a.method, a.seed, res, summ, env.cfg, a.setting, a.split, note=a.note,
                        fleet=a.fleet, ckpt=ck, opts={**opts, **json.loads(a.record_opts)}, tag=a.tag)
    print(json.dumps(dict(exp_id=exp_id, wens=summ["wens"], wens_ci=summ["wens_ci"], n=summ["n"], wall_s=wall)))
    if pool:
        pool.close()


if __name__ == "__main__":
    main()
