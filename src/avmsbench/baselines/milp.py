"""Rolling-horizon MILP dispatch (see docs/MILP.md).

Two information variants share the same model:
- "full":  complete current state (true vehicle positions/SOC, true outage and island structure, true repair
           times, true critical demand, true travel times).  Upper-bound reference.
- "stale": the same partial observations as the learning methods, taking the last received value
           (stale_belief): believed positions/SOC, believed outage from last bus reports, nominal demand,
           outage assumed to persist over the horizon, islands inferred from believed de-energised buses.
- "filter": hidden-state estimates supplied by an external estimator (GRU filter) plug into the same model.

Time grid: decision interval of 5 min, horizon = all remaining decision steps (<= 24).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from ..config import DEST_DEPOT, DEST_STAY

INF_T = 1e5


@dataclass
class MilpProblem:
    """Plain-numpy inputs for one scenario at one decision step."""
    n_veh: int                 # number of vehicle slots considered
    idle: np.ndarray           # [V] bool, may receive a new assignment
    committed_ap: np.ndarray   # [V] int, AP the vehicle is heading to / connected at, -1 none (fixed)
    eta: np.ndarray            # [V, A] minutes from now until the vehicle is connected and can discharge
    drive_kwh: np.ndarray      # [V, A] traction energy to reach AP a
    e_avail: np.ndarray        # [V] usable energy above floor (kWh)
    serve: np.ndarray          # [A, K] bool: AP a can supply facility k (same island)
    island_of_ap: np.ndarray   # [A] island id (-1: energised, cannot serve)
    island_of_fac: np.ndarray  # [K] island id (-1 energised)
    demand: np.ndarray         # [K, H] kW demand while out (0 when energised / restored)
    weight: np.ndarray         # [K]
    pmax: float
    dt: float                  # minutes per step
    H: int


def availability(eta, H, dt):
    """Fraction of each step interval [dt*t, dt*(t+1)) after time eta.  eta [..] -> [.., H]."""
    t0 = np.arange(H) * dt
    return np.clip((t0 + dt - eta[..., None]) / dt, 0.0, 1.0)


def build_and_solve(pb: MilpProblem, time_limit: float = 10.0, mip_gap: float = 1e-4, fixed_x=None, force=None):
    """force (R3 milpval scoring): {v: a} commits idle vehicle v to AP a now (a = -1: v takes no AP now);
    the remaining vehicles stay free, so the optimum is the MILP value of the committed first-stage decision."""
    V, A, K, H = pb.n_veh, pb.eta.shape[1], pb.demand.shape[0], pb.H
    dt = pb.dt
    alpha = availability(pb.eta, H, dt)                     # [V, A, H]
    useful_ap = pb.island_of_ap >= 0
    useful_ap &= pb.serve.any(1)
    # candidate (v, a) pairs
    pairs = []
    for v in range(V):
        if pb.committed_ap[v] >= 0:
            a = pb.committed_ap[v]
            if useful_ap[a] and alpha[v, a].sum() > 0:
                pairs.append((v, a, True))
            continue
        if not pb.idle[v]:
            continue
        for a in range(A):
            if useful_ap[a] and alpha[v, a].sum() > 0 and pb.drive_kwh[v, a] < pb.e_avail[v]:
                pairs.append((v, a, False))
    P = len(pairs)
    # variable layout: x[P] | p[P*H] | s[K*H]
    nx, npw, ns = P, P * H, K * H
    N = nx + npw + ns
    ix = lambda i: i
    ip = lambda i, t: nx + i * H + t
    isv = lambda k, t: nx + npw + k * H + t
    c = np.zeros(N)
    lb = np.zeros(N); ub = np.full(N, np.inf)
    integrality = np.zeros(N)
    for i, (v, a, fixed) in enumerate(pairs):
        integrality[ix(i)] = 1
        ub[ix(i)] = 1.0
        if fixed:
            lb[ix(i)] = 1.0
        if fixed_x is not None:
            val = 1.0 if (v, a) in fixed_x or fixed else 0.0
            lb[ix(i)] = ub[ix(i)] = val
        if force is not None and not fixed and v in force:
            val = 1.0 if force[v] == a else 0.0
            lb[ix(i)] = ub[ix(i)] = val
        c[ix(i)] = 1e-3 * pb.drive_kwh[v, a]                  # tie-break: shorter trips
    for k in range(K):
        for t in range(H):
            ub[isv(k, t)] = pb.demand[k, t]
            c[isv(k, t)] = -pb.weight[k] * dt / 60.0
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0

    def add(entries, l, h):
        nonlocal r
        for j, val in entries:
            rows.append(r); cols.append(j); vals.append(val)
        lo.append(l); hi.append(h); r += 1

    # one AP per vehicle
    by_v = {}
    for i, (v, a, fixed) in enumerate(pairs):
        by_v.setdefault(v, []).append(i)
    for v, idx in by_v.items():
        add([(ix(i), 1.0) for i in idx], 0.0, 1.0)
    # power bounds p <= pmax * alpha * x
    for i, (v, a, fixed) in enumerate(pairs):
        for t in range(H):
            cap = pb.pmax * alpha[v, a, t]
            if cap <= 0:
                ub[ip(i, t)] = 0.0
            else:
                add([(ip(i, t), 1.0), (ix(i), -cap)], -np.inf, 0.0)
    # energy per vehicle
    for v, idx in by_v.items():
        ent = []
        for i in idx:
            a = pairs[i][1]
            ent += [(ip(i, t), dt / 60.0) for t in range(H)]
            ent.append((ix(i), pb.drive_kwh[v, a]))
        add(ent, -np.inf, max(pb.e_avail[v], 0.0))
    # island balance: served in island <= supplied in island
    islands = sorted(set(int(x) for x in pb.island_of_fac if x >= 0))
    for isl in islands:
        ks = [k for k in range(K) if pb.island_of_fac[k] == isl]
        ps = [i for i, (v, a, f) in enumerate(pairs) if pb.island_of_ap[a] == isl]
        for t in range(H):
            ent = [(isv(k, t), 1.0) for k in ks] + [(ip(i, t), -1.0) for i in ps]
            add(ent, -np.inf, 0.0)
    # facilities energised (island -1) get s = 0 via demand=0 assumed by caller
    t0 = time.perf_counter()
    if r > 0:
        Amat = sp.csr_matrix((vals, (rows, cols)), shape=(r, N))
        cons = [LinearConstraint(Amat, lo, hi)]
    else:
        cons = []
    res = milp(c, constraints=cons, integrality=integrality, bounds=Bounds(lb, ub),
               options={"time_limit": time_limit, "mip_rel_gap": mip_gap, "disp": False})
    solve_s = time.perf_counter() - t0
    out = dict(status=int(res.status), solve_s=solve_s, obj=float(-res.fun) if res.x is not None else 0.0,
               n_var=N, n_bin=P, assign={}, p0={})
    if res.x is not None:
        x = res.x
        for i, (v, a, fixed) in enumerate(pairs):
            if x[ix(i)] > 0.5:
                out["assign"][v] = a
                out["p0"][v] = float(x[ip(i, 0)])
    return out


def plan_to_actions(pb: MilpProblem, sol, at_ap, soc_low_mask, n_ap=5):
    """Map the first step of the plan to env actions for one scenario."""
    V = pb.n_veh
    dest = np.full(V, DEST_STAY, dtype=np.int64)
    level = np.zeros(V, dtype=np.int64)
    for v in range(V):
        if not pb.idle[v]:
            continue
        a = sol["assign"].get(v, -1)
        if a >= 0:
            dest[v] = a
            p0 = sol["p0"].get(v, 0.0)
            # vehicles not yet connected: full level (islands curtail proportionally, no energy is lost)
            if at_ap[v] == a and pb.eta[v, a] <= 0:
                level[v] = int(min(2, math.ceil(p0 / (pb.pmax / 2) - 1e-6)))
            else:
                level[v] = 2
        elif soc_low_mask[v]:
            dest[v] = DEST_DEPOT
    return dest, level


def value_worker(args):
    """R3: list of (pb, force) -> list of objective values (one pool task per scenario-particle row)."""
    pb, forces, tl = args
    return [build_and_solve(pb, time_limit=tl, force=f)["obj"] for f in forces]


def solve_worker(args):
    pb, tl = args
    sol = build_and_solve(pb, time_limit=tl)
    return sol
