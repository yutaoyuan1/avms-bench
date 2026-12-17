"""Recurrent MAPPO baseline: shared recurrent actor with per-slot head (same observation as the WM agent),
centralised critic with masked mean pooling over vehicle embeddings (CTDE: the critic may also see the
simulator's hidden-state labels during training, never at execution)."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import N_DEST, N_LEVEL
from .env import VEH_F
from .utils_standalone import mlp

A_SLOT = N_DEST + N_LEVEL


@dataclass
class MappoConfig:
    obs_dim: int = 1134
    n_slot: int = 24
    hid_dim: int = 76 + 33 + 3      # hidden labels for the critic
    hidden: int = 256
    gru: int = 256
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    ent: float = 0.01
    vf: float = 0.5
    epochs: int = 4
    minibatch: int = 256            # episodes per minibatch
    n_env: int = 1024
    reward_scale: float = 0.01
    critic_hidden_state: bool = True


class MappoNet(nn.Module):
    def __init__(self, c: MappoConfig):
        super().__init__()
        self.c = c
        self.enc = mlp(c.obs_dim, c.hidden, c.hidden, n=1)
        self.gru = nn.GRUCell(c.hidden, c.gru)
        self.head = mlp(c.gru + VEH_F, c.hidden, A_SLOT, n=2)
        # critic
        self.veh_emb = mlp(VEH_F, 128, 128, n=1)
        rest = c.obs_dim - c.n_slot * VEH_F
        self.glob = mlp(rest + (c.hid_dim if c.critic_hidden_state else 0), c.hidden, c.hidden, n=1)
        self.vgru = nn.GRUCell(128 + c.hidden, c.gru)
        self.vout = mlp(c.gru, c.hidden, 1, n=1)

    def init_state(self, B, dev):
        return torch.zeros(B, self.c.gru, device=dev), torch.zeros(B, self.c.gru, device=dev)

    def actor_step(self, obs, h):
        h = self.gru(self.enc(obs), h)
        vf = obs[:, : self.c.n_slot * VEH_F].reshape(obs.shape[0], self.c.n_slot, VEH_F)
        g = h.unsqueeze(1).expand(-1, self.c.n_slot, -1)
        out = self.head(torch.cat([g, vf], -1))
        return out[..., :N_DEST], out[..., N_DEST:], h

    def critic_step(self, obs, hid, present, hv):
        c = self.c
        vf = obs[:, : c.n_slot * VEH_F].reshape(obs.shape[0], c.n_slot, VEH_F)
        e = self.veh_emb(vf)
        m = present.float().unsqueeze(-1)
        pooled = (e * m).sum(1) / m.sum(1).clamp(min=1)
        rest = obs[:, c.n_slot * VEH_F:]
        if c.critic_hidden_state:
            rest = torch.cat([rest, hid], -1)
        hv = self.vgru(torch.cat([pooled, self.glob(rest)], -1), hv)
        return self.vout(hv).squeeze(-1), hv


def hidden_vec(env):
    h = env.hidden()
    return torch.cat([h["link_blocked"], h["bus_out"], h["fac_rem"]], -1)


class MappoPolicy:
    name = "mappo"

    def __init__(self, env, net: MappoNet, seed=0, sample=True):
        self.env, self.net = env, net
        self.gen = torch.Generator(device=env.dev).manual_seed(seed)
        self.sample = sample

    @classmethod
    def load(cls, ckpt, env, seed=0, **opts):
        s = torch.load(ckpt, weights_only=False, map_location=env.dev)
        net = MappoNet(MappoConfig(**s["cfg"])).to(env.dev)
        net.load_state_dict(s["net"]); net.eval()
        return cls(env, net, seed=seed)

    def reset(self):
        self.h, _ = self.net.init_state(self.env.B, self.env.dev)

    @torch.no_grad()
    def act(self, obs):
        ld, ll, self.h = self.net.actor_step(obs, self.h)
        if self.sample:
            d = torch.multinomial(F.softmax(ld, -1).reshape(-1, N_DEST), 1, generator=self.gen).view(ld.shape[:-1])
            l = torch.multinomial(F.softmax(ll, -1).reshape(-1, N_LEVEL), 1, generator=self.gen).view(ll.shape[:-1])
        else:
            d, l = ld.argmax(-1), ll.argmax(-1)
        return d, l
