"""Greedy rule (lower bound): nearest available vehicles go to the critical facility with the largest
weighted shortfall, using only the stale belief."""
from __future__ import annotations

import math

import torch

from ..belief import stale_belief
from ..config import DEST_DEPOT, DEST_STAY
from ..road import INF

# designated AP for each facility (electrically nearest AP upstream on the same lateral)
FAC_AP = (0, 2, 4)


class Greedy:
    name = "greedy"

    def __init__(self, env):
        self.env = env

    def reset(self):
        pass

    @torch.no_grad()
    def act(self, obs=None):
        env, w, c = self.env, self.env.w, self.env.cfg
        bel = stale_belief(env)
        B, V = env.B, env.V
        dev = env.dev
        dest = torch.full((B, V), DEST_STAY, dtype=torch.long, device=dev)
        level = torch.zeros(B, V, dtype=torch.long, device=dev)
        idle = env.can_act()
        low = bel["soc"] < c.soc_low + 0.02
        free = idle & ~low & env.present
        bi = torch.arange(B, device=dev).unsqueeze(1)
        order = sorted(range(len(c.fac_bus)), key=lambda k: -c.fac_weight[k])
        for k in order:
            a = FAC_AP[k]
            need = math.ceil(c.fac_kw[k] / c.pmax_kw)
            fo = bel["fac_out"][:, k]
            # vehicles already committed to this AP (heading there or connected there)
            committed = env.present & (((env.transit) & (env.cmd_dest == a)) | ((env.at_ap == a) & ~low))
            # idle vehicles already at the AP keep discharging
            stay_here = free & (env.at_ap == a)
            n_have = committed.sum(1)
            rem_need = (need - n_have).clamp(min=0) * fo
            ap_node = w.ap_node[a]
            tt = bel["dist"][bi, bel["node"], ap_node.expand(B, V)] if False else bel["dist"][bi.expand(B, V), bel["node"], ap_node]
            cand = free & ~stay_here
            tt = torch.where(cand & (tt < INF / 2), tt, torch.full_like(tt, INF))
            rank = tt.argsort(1).argsort(1)
            pick = cand & (tt < INF / 2) & (rank < rem_need.unsqueeze(1))
            go = (pick | stay_here) & fo.unsqueeze(1)
            dest = torch.where(go, torch.full_like(dest, a), dest)
            level = torch.where(go, torch.full_like(level, 2), level)
            free = free & ~go
        # low-SOC idle vehicles return to depot
        dest = torch.where(idle & low, torch.full_like(dest, DEST_DEPOT), dest)
        # idle vehicles connected at an AP whose facility is believed restored: stop discharging
        return dest, level
