"""MILP vs exhaustive enumeration on small instances (docs/MILP.md section 'validation')."""
import itertools

import numpy as np

from avmsbench.baselines.milp import MilpProblem, build_and_solve


def brute_force(pb):
    """Enumerate assignments (none / each AP) and discrete power levels {0, pmax/2, pmax} per step."""
    V, A, K, H = pb.n_veh, pb.eta.shape[1], pb.demand.shape[0], pb.H
    dt = pb.dt
    best = 0.0
    levels = [0.0, pb.pmax / 2, pb.pmax]
    for assign in itertools.product(range(-1, A), repeat=V):
        ok = True
        for v, a in enumerate(assign):
            if a >= 0 and (pb.island_of_ap[a] < 0 or pb.drive_kwh[v, a] >= pb.e_avail[v]):
                ok = False
        if not ok:
            continue
        act = [v for v in range(V) if assign[v] >= 0]
        for lv in itertools.product(levels, repeat=len(act) * H):
            p = np.zeros((V, H))
            for i, v in enumerate(act):
                p[v] = lv[i * H:(i + 1) * H]
                a = assign[v]
                avail = np.clip((np.arange(H) * dt + dt - pb.eta[v, a]) / dt, 0, 1)
                if (p[v] > pb.pmax * avail + 1e-9).any():
                    ok = False; break
                if p[v].sum() * dt / 60 + pb.drive_kwh[v, a] > pb.e_avail[v] + 1e-9:
                    ok = False; break
            if not ok:
                ok = True
                continue
            obj = 0.0
            for t in range(H):
                for isl in set(pb.island_of_fac[pb.island_of_fac >= 0]):
                    sup = sum(p[v, t] for v in act if pb.island_of_ap[assign[v]] == isl)
                    ks = sorted([k for k in range(K) if pb.island_of_fac[k] == isl], key=lambda k: -pb.weight[k])
                    for k in ks:
                        s = min(pb.demand[k, t], sup)
                        sup -= s
                        obj += pb.weight[k] * s * dt / 60
            obj -= 1e-3 * sum(pb.drive_kwh[v, assign[v]] for v in act)
            best = max(best, obj)
    return best


def brute_force_lp(pb):
    """Enumerate assignments; for each, solve the power-dispatch LP with an independently written dense
    formulation (scipy linprog)."""
    from scipy.optimize import linprog
    V, A, K, H = pb.n_veh, pb.eta.shape[1], pb.demand.shape[0], pb.H
    dt = pb.dt
    best = 0.0
    for assign in itertools.product(range(-1, A), repeat=V):
        act = [v for v in range(V) if assign[v] >= 0]
        if any(pb.island_of_ap[assign[v]] < 0 or pb.drive_kwh[v, assign[v]] >= pb.e_avail[v] for v in act):
            continue
        nP = len(act) * H; nS = K * H
        c = np.zeros(nP + nS)
        bounds = []
        for i, v in enumerate(act):
            avail = np.clip((np.arange(H) * dt + dt - pb.eta[v, assign[v]]) / dt, 0, 1)
            bounds += [(0, pb.pmax * avail[t]) for t in range(H)]
        for k in range(K):
            for t in range(H):
                c[nP + k * H + t] = -pb.weight[k] * dt / 60
                bounds.append((0, pb.demand[k, t] if pb.island_of_fac[k] >= 0 else 0))
        Aub, bub = [], []
        for i, v in enumerate(act):
            row = np.zeros(nP + nS); row[i * H:(i + 1) * H] = dt / 60
            Aub.append(row); bub.append(pb.e_avail[v] - pb.drive_kwh[v, assign[v]])
        for isl in set(pb.island_of_fac[pb.island_of_fac >= 0]):
            for t in range(H):
                row = np.zeros(nP + nS)
                for k in range(K):
                    if pb.island_of_fac[k] == isl:
                        row[nP + k * H + t] = 1
                for i, v in enumerate(act):
                    if pb.island_of_ap[assign[v]] == isl:
                        row[i * H + t] = -1
                Aub.append(row); bub.append(0.0)
        r = linprog(c, A_ub=np.array(Aub) if Aub else None, b_ub=np.array(bub) if bub else None, bounds=bounds)
        obj = -r.fun - 1e-3 * sum(pb.drive_kwh[v, assign[v]] for v in act)
        best = max(best, obj)
    return best


def make(seed):
    rng = np.random.default_rng(seed)
    V, A, K, H = 2, 2, 2, 3
    eta = rng.choice([0.0, 5.0, 10.0, 1e5], size=(V, A))
    return MilpProblem(n_veh=V, idle=np.ones(V, bool), committed_ap=-np.ones(V, int), eta=eta,
                       drive_kwh=rng.choice([0.0, 1.0, 2.0], size=(V, A)),
                       e_avail=rng.choice([2.0, 4.0, 10.0], size=V) if seed < 12 else np.full(V, 50.0),
                       serve=np.array([[True, False], [False, True]]) if seed % 2 else np.ones((A, K), bool),
                       island_of_ap=np.array([1, 2]) if seed % 2 else np.array([1, 1]),
                       island_of_fac=np.array([1, 2]) if seed % 2 else np.array([1, 1]),
                       demand=rng.choice([0.0, 20.0, 40.0], size=(K, H)), weight=np.array([3.0, 1.0]),
                       pmax=40.0, dt=5.0, H=H)


def test_milp_matches_exhaustive_lp():
    for seed in range(24):
        pb = make(seed)
        sol = build_and_solve(pb, time_limit=10)
        assert abs(sol["obj"] - brute_force_lp(pb)) < 1e-4, seed


def test_milp_vs_discrete_levels():
    for seed in range(24):
        pb = make(seed)
        sol = build_and_solve(pb, time_limit=10)
        bf = brute_force(pb)
        # continuous power can only do better than the 3 discrete levels
        assert sol["obj"] >= bf - 1e-6, (seed, sol["obj"], bf)
        if seed >= 12:   # energy not binding: optimum attained at discrete levels (demand multiples of 20)
            assert abs(sol["obj"] - bf) < 1e-6, seed
