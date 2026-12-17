"""Offline training data from a mix of behaviour policies (random, greedy, noisy greedy).  No MILP."""
from __future__ import annotations

import torch

from . import scenarios as S
from .baselines.greedy import Greedy
from .config import N_DEST, N_LEVEL


class MixedBehaviour:
    """Per-episode behaviour type: 0 random, 1 greedy, 2 noisy greedy (epsilon per episode)."""

    def __init__(self, env, gen: torch.Generator, p=(1 / 3, 1 / 3, 1 / 3)):
        self.env = env
        self.g = gen
        self.p = torch.tensor(p)
        self.greedy = Greedy(env)

    def reset(self):
        B = self.env.B
        self.kind = torch.multinomial(self.p, B, replacement=True, generator=self.g).to(self.env.dev)
        self.eps = (torch.rand(B, generator=self.g) * 0.4 + 0.1).to(self.env.dev)

    def act(self, obs=None):
        env = self.env
        B, V = env.B, env.V
        gd, gl = self.greedy.act()
        rd = torch.randint(0, N_DEST, (B, V), generator=self.g).to(env.dev)
        rl = torch.randint(0, N_LEVEL, (B, V), generator=self.g).to(env.dev)
        u = torch.rand(B, V, generator=self.g).to(env.dev)
        use_rand = (self.kind == 0).unsqueeze(1) | ((self.kind == 2).unsqueeze(1) & (u < self.eps.unsqueeze(1)))
        return torch.where(use_rand, rd, gd), torch.where(use_rand, rl, gl)


@torch.no_grad()
def collect(env, policy, scen, record_hidden=True):
    """Roll one batch; returns dict of tensors (CPU): obs [B,T+1,D] f16, dest/level [B,T,V] u8, reward [B,T],
    can_act [B,T+1,V] bool, hidden labels [B,T+1,...], served_kw [B,T,K], ens [B,T,K]."""
    T = env.cfg.T
    obs = env.reset(scen)
    policy.reset()
    O, D, L, R, M, HB, HL, HF, SK, EN = [], [], [], [], [], [], [], [], [], []

    def rec_hidden():
        h = env.hidden()
        HL.append(h["link_blocked"].bool().cpu()); HB.append(h["bus_out"].bool().cpu())
        HF.append(h["fac_rem"].half().cpu())

    O.append(obs.half().cpu()); M.append(env.can_act().cpu()); rec_hidden()
    for t in range(T):
        d, l = policy.act(obs)
        obs, r, done, info = env.step(d, l)
        D.append(d.to(torch.uint8).cpu()); L.append(l.to(torch.uint8).cpu()); R.append(r.cpu())
        SK.append(info["served_kw"].half().cpu()); EN.append(info["ens"].half().cpu())
        O.append(obs.half().cpu()); M.append(env.can_act().cpu()); rec_hidden()
    st = lambda xs: torch.stack(xs, 1)
    return dict(obs=st(O), dest=st(D), level=st(L), reward=st(R), can_act=st(M), present=env.present.cpu(),
                link_blocked=st(HL), bus_out=st(HB), fac_rem=st(HF), served_kw=st(SK), ens=st(EN),
                n_veh=scen["n_veh"].cpu())
