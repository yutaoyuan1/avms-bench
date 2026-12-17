"""GRU filter baseline: supervised estimate of the hidden state (road blocked set, outage extent, remaining repair
time) from the observation history; the estimate is handed to the same rolling MILP (filter-then-optimise)."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .belief import stale_belief
from .road import INF
from .utils_standalone import mlp


@dataclass
class GRUConfig:
    obs_dim: int = 1134
    hidden: int = 256
    gru: int = 256
    n_link: int = 76
    n_bus: int = 33
    n_fac: int = 3
    lr: float = 1e-3


class GRUNet(nn.Module):
    def __init__(self, c: GRUConfig):
        super().__init__()
        self.c = c
        self.enc = mlp(c.obs_dim, c.hidden, c.hidden, n=1)
        self.gru = nn.GRU(c.hidden, c.gru, batch_first=True)
        self.head = mlp(c.gru, c.hidden, c.n_link + c.n_bus + c.n_fac, n=1)

    def forward(self, obs, h=None):
        y, h = self.gru(self.enc(obs), h)
        o = self.head(y)
        c = self.c
        return o[..., :c.n_link], o[..., c.n_link:c.n_link + c.n_bus], o[..., c.n_link + c.n_bus:], h

    def loss(self, b):
        lk, bs, fc, _ = self(b["obs"])
        l = (F.binary_cross_entropy_with_logits(lk, b["link"]) + F.binary_cross_entropy_with_logits(bs, b["bus"])
             + F.mse_loss(torch.sigmoid(fc), b["fac"]) * 10)
        with torch.no_grad():
            pl = (lk > 0).float(); tp = (pl * b["link"]).sum()
            f1 = 2 * tp / (pl.sum() + b["link"].sum()).clamp(min=1)
            acc = ((bs > 0).float() == b["bus"]).float().mean()
            mae = (torch.sigmoid(fc) - b["fac"]).abs().mean() * 120
        return l, dict(loss=l.item(), link_f1=f1.item(), bus_acc=acc.item(), fac_mae_min=mae.item())


class GRUEstimator:
    def __init__(self, net: GRUNet, env):
        self.net, self.env = net, env

    @classmethod
    def load(cls, ckpt, env):
        s = torch.load(ckpt, weights_only=False, map_location=env.dev)
        net = GRUNet(GRUConfig(**s["cfg"])).to(env.dev)
        net.load_state_dict(s["net"]); net.eval()
        return cls(net, env)

    def reset(self):
        self.h = None
        self.t_seen = -1

    @torch.no_grad()
    def estimate(self, env):
        if env.t != self.t_seen:
            obs = env.obs().unsqueeze(1)
            lk, bs, fc, self.h = self.net(obs, self.h)
            self.cur = (lk[:, 0], bs[:, 0], fc[:, 0])
            self.t_seen = env.t
        lk, bs, fc = self.cur
        w, c = env.w, env.cfg
        bel = stale_belief(env)
        bus_out = bs > 0
        rem = torch.sigmoid(fc) * 120.0
        restore = torch.where(rem > 118.0, torch.full_like(rem, 1e5), rem)
        # travel times: stale belief, with links estimated blocked removed; dark links from estimated outage
        tt = bel["tt"].clone()
        blocked = lk > 0
        tt = torch.where(blocked, torch.full_like(tt, INF), tt)
        dist, _ = w.road.shortest(tt)
        return dict(bus_out=bus_out, fac_restore_min=restore, dist=dist)


class GRUEVEstimator(GRUEstimator):
    """GRU filter + EV-MILP handling: the GRU filter's estimates with a conservative outage and travel-time handling:
      outage set = stale outage set minus buses the GRU is confident are energised (P(out) <= tau);
      outage assumed to persist (no restoration-time weighting);
      travel times = BPR at the demand multiplier inferred from the speed reports (utils_standalone.dm_evidence, the
      model-free inverse-BPR estimate) with dark links from the outage set, closures = reported blocked | GRU blocked
      | ODD; reported speeds are not kept (as in the EV anchor).
    Evaluation only, nothing tuned."""

    def __init__(self, net, env, tau=0.15):
        super().__init__(net, env)
        self.tau = tau

    @classmethod
    def load(cls, ckpt, env, tau=0.15):
        base = GRUEstimator.load(ckpt, env)
        return cls(base.net, env, tau)

    @torch.no_grad()
    def estimate(self, env):
        if env.t != self.t_seen:
            obs = env.obs().unsqueeze(1)
            lk, bs, fc, self.h = self.net(obs, self.h)
            self.cur = (lk[:, 0], bs[:, 0], fc[:, 0])
            self.t_seen = env.t
        lk, bs, fc = self.cur
        from .utils_standalone import dm_evidence
        w, c = env.w, env.cfg
        bel = stale_belief(env)
        pb = torch.sigmoid(bs)
        bus_out = bel["bus_out"] & (pb > self.tau)
        bus_out[:, 0] = False
        restore = torch.full((env.B, len(c.fac_bus)), 1e5, device=env.dev)
        road = dict(flow=w.road.flow, cap=w.road.cap, b=w.road.b, pw=w.road.pw)
        dmv = dm_evidence(env.obs(), env.V, env.nb, road)[:, 0]
        tt = w.road.bpr(dmv) * c.tt_mult
        if c.dark_on:
            nd = bus_out.gather(1, w.node_bus.unsqueeze(0).expand(env.B, -1))
            dark = nd[:, w.road.src] | nd[:, w.road.dst]
            tt = torch.where(dark, tt * c.dark_mult, tt)
        blocked = (env.mem_link_ever & (env.mem_link <= 0)) | (lk > 0)
        if c.odd_on:
            blocked = blocked | env.s["odd_closed"]
        dist, _ = w.road.shortest(torch.where(blocked, torch.full_like(tt, INF), tt))
        return dict(bus_out=bus_out, fac_restore_min=restore, dist=dist)
