"""Helpers used by the baselines, copied byte for byte from the research code (function bodies unchanged).

mlp, encode_actions, permute_slots: generic network / data-preparation helpers.
dm_evidence: model-free estimate of the background demand multiplier by inverting the public BPR travel-time
function on the reported link speeds (no learned parameters)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import N_DEST, N_LEVEL
from .env import VEH_F

A_SLOT = N_DEST + N_LEVEL


def mlp(i, h, o, n=2, act=nn.SiLU, ln=True):
    layers = []
    d = i
    for _ in range(n):
        layers += [nn.Linear(d, h)] + ([nn.LayerNorm(h)] if ln else []) + [act()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


def encode_actions(dest, level, can_act):
    """dest, level [..., V] long; can_act [..., V] bool -> [..., V*10]"""
    a = torch.cat([F.one_hot(dest.long(), N_DEST), F.one_hot(level.long(), N_LEVEL)], -1).float()
    a = a * can_act.unsqueeze(-1).float()
    return a.flatten(-2)


def permute_slots(obs, dest, level, mask, present, perm):
    """Apply a slot permutation perm [B, V] to obs vehicle block and per-slot arrays (consistently over time)."""
    B, T1, D = obs.shape
    V = perm.shape[1]
    vb = obs[..., : V * VEH_F].reshape(B, T1, V, VEH_F)
    idx = perm.view(B, 1, V, 1).expand(B, T1, V, VEH_F)
    vb = vb.gather(2, idx)
    obs = torch.cat([vb.reshape(B, T1, V * VEH_F), obs[..., V * VEH_F:]], -1)
    g = lambda x: x.gather(-1, perm.view(B, 1, V).expand(B, x.shape[1], V))
    return obs, g(dest), g(level), g(mask), present.gather(1, perm)


DM_GRID = torch.linspace(0.2, 1.0, 81)


def dm_evidence(obs, n_slot, n_bus, road, tt_mult=1.0, dark_mult=2.0, bus_f=6, link_f=5):
    """R3: direct evidence on the (static, hidden) demand multiplier from the speed reports in the observation.
    A reported, non-blocked link with speed ratio s = fftt/tt satisfies 1/s = tt_mult * d * BPR(dm)/fftt with
    d in {1 (lit), dark_mult (signal outage)}.  For a grid of dm values, each reported link contributes the squared
    log-residual of the better of the two hypotheses (capped); returns [..., 4]:
    (grid argmin dm, log of a pseudo-posterior sd (sigma 0.02 in log-ratio, weighted by the link's sensitivity),
     number of reported links / m, any report).  Uses only dispatcher information (obs + public BPR parameters)."""
    flow, cap, b, pw, m = road["flow"], road["cap"], road["b"], road["pw"], road["flow"].shape[0]
    i0 = n_slot * VEH_F + n_bus * bus_f
    lk = obs[..., i0:i0 + m * link_f].reshape(*obs.shape[:-1], m, link_f)
    spd, ever = lk[..., 2], lk[..., 3] > 0.5
    rep = ever & (spd > 1e-3)
    g = DM_GRID.to(obs.device)
    pred = torch.log(tt_mult * (1 + b.unsqueeze(-1) * ((flow.unsqueeze(-1) * g) / cap.unsqueeze(-1)) ** pw.unsqueeze(-1)))   # [m, G]
    lo = torch.log(1.0 / spd.clamp(min=1e-3)).unsqueeze(-1)                                                      # [..., m, 1]
    r0 = (lo - pred) ** 2
    r1 = (lo - pred - math.log(dark_mult)) ** 2
    r = torch.minimum(r0, r1).clamp(max=0.25) * rep.unsqueeze(-1).float()
    sse = r.sum(-2)                                                                                               # [..., G]
    ll = -sse / (2 * 0.02 ** 2)
    w = torch.softmax(ll, -1)
    mu = (w * g).sum(-1)
    sd = ((w * (g - mu.unsqueeze(-1)) ** 2).sum(-1)).clamp(min=1e-8).sqrt()
    n = rep.float().sum(-1)
    has = (n > 0).float()
    est = torch.where(n > 0, g[sse.argmin(-1)], torch.full_like(mu, 0.55))
    lsd = torch.where(n > 0, torch.log(sd + 1e-3), torch.full_like(mu, math.log(0.15)))
    return torch.stack([est, lsd, n / m, has], -1)
