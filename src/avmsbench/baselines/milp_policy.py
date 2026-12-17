"""Builds per-scenario MILP problems from the env (full info / stale telemetry / filtered estimates)."""
from __future__ import annotations

import time

import numpy as np
import torch

from ..belief import stale_belief, true_belief
from ..config import DEST_DEPOT, DEST_STAY
from ..road import INF
from .milp import MilpProblem, build_and_solve, plan_to_actions, solve_worker


def islands_from_bus_out(bus_out: np.ndarray, parent: np.ndarray) -> np.ndarray:
    """bus_out [n] bool -> island id per bus = topmost bus of the connected de-energised region, -1 if energised."""
    n = len(bus_out)
    isl = -np.ones(n, dtype=int)
    for j in range(n):
        if not bus_out[j]:
            continue
        r = j
        while parent[r] >= 0 and bus_out[parent[r]]:
            r = parent[r]
        isl[j] = r
    return isl


class MilpPolicy:
    def __init__(self, env, mode="full", pool=None, time_limit=10.0, estimator=None, correct=False):
        assert mode in ("full", "stale", "filter")
        self.env = env
        self.mode = mode
        self.pool = pool
        self.tl = time_limit
        self.estimator = estimator
        self.name = f"milp_{mode}" + ("_corr" if correct else "")
        # E7 hand correction: the operator knows the mismatch magnitudes (travel-time factor, SOC reporting bias)
        self.corr = dict(tt_mult=env.cfg.tt_mult, soc_bias=env.cfg.soc_obs_bias) if correct else None
        self.solve_times = []
        self.parent = env.w.gd.parent

    def _stale(self):
        return stale_belief(env=self.env, **(self.corr or {}))

    def reset(self):
        self.solve_times = []
        if self.estimator is not None:
            self.estimator.reset()

    def problems(self):
        env, w, c = self.env, self.env.w, self.env.cfg
        B, V, A, K = env.B, env.V, env.n_ap, env.n_fac
        H = c.T - env.t
        minute = env.minute
        frac_out_est = None
        if self.mode == "full":
            bel = true_belief(env)
            eta_extra = bel["eta_extra"]
            bus_out = env.bus_out
            # restoration time of each facility (minutes from now)
            rem = torch.where(env.fault, env.s["repair"] - minute, torch.zeros_like(env.s["repair"]))
            anc = w.grid.anc[w.fac_bus]
            restore = (anc.unsqueeze(0) * rem.unsqueeze(1)).amax(2)            # [B, K]
            demand_kw = env.crit_kw
            at_ap = env.at_ap
            conn_eta = (env.conn_ready - minute).clamp(min=0)
        else:
            bel = self._stale()
            eta_extra = torch.zeros(B, V, device=env.dev)
            bus_out = bel["bus_out"]
            if self.mode == "filter":
                est = self.estimator.estimate(env)
                bus_out = est["bus_out"]
                restore = est["fac_restore_min"]
                bel["dist"] = est["dist"]
                demand_kw = est.get("demand_kw", w.fac_kw.unsqueeze(0).expand(B, -1))
                frac_out_est = est.get("frac_out")      # [B, K, H] expected outage fraction (R2 belief EV-MILP)
                if "soc" in est:                        # R3 belief vehicle state (EV-MILP 'belveh')
                    bel["soc"] = est["soc"]
            else:
                restore = torch.full((B, K), 1e5, device=env.dev)
                demand_kw = w.fac_kw.unsqueeze(0).expand(B, -1)
            # dispatcher-known: idle vehicle whose last command targeted an AP is assumed connected there
            idle = ~env.transit
            at_ap = torch.where(idle & (env.cmd_dest < A) & (env.cmd_step >= 0), env.cmd_dest, torch.full_like(env.cmd_dest, -1))
            conn_eta = torch.zeros(B, V, device=env.dev)
        node = bel["node"]
        bi = torch.arange(B, device=env.dev).view(B, 1, 1)
        dist = bel["dist"][bi, node.unsqueeze(2), w.ap_node.view(1, 1, A)]       # [B, V, A]
        delay = max(env.dispatch_delay - minute, 0.0)
        eta = eta_extra.unsqueeze(2) + dist + c.connect_min + delay
        eta = torch.where(dist >= INF / 2, torch.full_like(eta, 1e5), eta)
        drive = dist.clamp(max=1e4) * c.drive_kw / 60.0
        # vehicles already at AP a
        ar = torch.arange(A, device=env.dev).view(1, 1, A)
        here = at_ap.unsqueeze(2) == ar
        eta = torch.where(here, conn_eta.unsqueeze(2).expand(-1, -1, A), eta)
        drive = torch.where(here, torch.zeros_like(drive), drive)
        # committed vehicles (in transit to an AP)
        committed = torch.where(env.transit & (env.cmd_dest < A), env.cmd_dest, torch.full_like(env.cmd_dest, -1))
        if self.mode == "filter" and "commit_eta" in est:   # R3: belief remaining travel time of committed vehicles
            ce = (est["commit_eta"] + c.connect_min + delay).unsqueeze(2).expand(-1, -1, A)
            isc = (committed.unsqueeze(2) == ar)
            eta = torch.where(isc, ce, eta)
        e_avail = ((bel["soc"] - c.soc_floor).clamp(min=0) * c.batt_kwh)
        fac_out_np = None
        to = lambda x: x.detach().cpu().numpy()
        eta, drive, e_avail, bus_out, restore, demand_kw = map(to, (eta, drive, e_avail, bus_out, restore, demand_kw))
        frac_out_np = None
        if self.mode == "filter" and frac_out_est is not None:
            frac_out_np = to(frac_out_est)
        idle_np = to(env.can_act()); committed = to(committed); present = to(env.present)
        if self.mode == "full":
            roots = to(env.root)
        pbs = []
        tgrid = np.arange(H) * c.dt_min
        for b in range(B):
            if self.mode == "full":
                isl = np.where(roots[b] != 0, roots[b], -1)
            else:
                isl = islands_from_bus_out(bus_out[b].astype(bool), self.parent)
            isl_ap = isl[c.ap_bus,]
            isl_fac = isl[list(c.fac_bus)]
            serve = (isl_ap[:, None] == isl_fac[None, :]) & (isl_fac[None, :] >= 0)
            frac_out = np.clip((restore[b][:, None] - tgrid[None, :]) / c.dt_min, 0, 1)   # [K, H]
            if self.mode == "filter" and frac_out_np is not None:
                frac_out = frac_out_np[b][:, :H]
            dem = demand_kw[b][:, None] * frac_out * (isl_fac[:, None] >= 0)
            nv = V
            pbs.append(MilpProblem(n_veh=nv, idle=idle_np[b] & present[b], committed_ap=committed[b],
                                   eta=eta[b], drive_kwh=drive[b], e_avail=e_avail[b], serve=serve,
                                   island_of_ap=isl_ap, island_of_fac=isl_fac, demand=dem,
                                   weight=np.array(c.fac_weight), pmax=c.pmax_kw, dt=float(c.dt_min), H=H))
        return pbs, to(at_ap)

    def act(self, obs=None):
        env, c = self.env, self.env.cfg
        t0 = time.perf_counter()
        pbs, at_ap = self.problems()
        if self.pool is not None:
            sols = self.pool.map(solve_worker, [(pb, self.tl) for pb in pbs], chunksize=max(1, len(pbs) // 64))
        else:
            sols = [build_and_solve(pb, self.tl) for pb in pbs]
        if self.mode == "full":
            soc = env.soc
        else:
            soc = self._stale()["soc"]
        low = (soc < c.soc_low + 0.02).cpu().numpy()
        D = np.zeros((env.B, env.V), dtype=np.int64); L = np.zeros_like(D)
        for b, (pb, sol) in enumerate(zip(pbs, sols)):
            D[b], L[b] = plan_to_actions(pb, sol, at_ap[b], low[b])
            self.solve_times.append(sol["solve_s"])
        self.last_sols = sols
        return torch.as_tensor(D, device=env.dev), torch.as_tensor(L, device=env.dev)
