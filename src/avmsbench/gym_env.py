"""Gymnasium-style single-episode wrapper around the vectorised simulator (VecEnv with batch size 1).

    from avmsbench.gym_env import AVMSEnv
    env = AVMSEnv(system="ieee33_siouxfalls")
    obs, info = env.reset(options={"split": "test", "index": 0})
    obs, reward, terminated, truncated, info = env.step({"dest": dest, "level": level})

Observation: the dispatcher observation vector env.obs() (float32, length 1134 on System 1).
Action: {"dest": int array [24], "level": int array [24]} per vehicle slot; dest 0-4 = access point, 5 = stay,
6 = depot; level 0 / 1 / 2 = no / half / full discharge.  Slots that cannot act (moving, absent) are ignored.
Hidden state (bus outage, link closure, remaining repair minutes, demand multiplier) is only returned in
info["privileged"] when the environment is created with privileged=True.  At the end of the episode info["episode"]
holds the evaluation metrics (wens, ens, first_supply, auc, ...).  gymnasium is optional: when it is installed the
class derives from gymnasium.Env and defines observation_space and action_space.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import scenarios as S
from .config import SYSTEMS, EnvConfig
from .env import VecEnv
from .world import World

try:
    import gymnasium as gym
    from gymnasium import spaces
    _Base = gym.Env
except ImportError:          # gymnasium is optional
    gym = spaces = None
    _Base = object

ROOT = Path(__file__).resolve().parents[2]
_KEY = {v["name"]: k for k, v in SYSTEMS.items()}


class AVMSEnv(_Base):
    metadata = {"render_modes": []}

    def __init__(self, system: str = "ieee33_siouxfalls", privileged: bool = False, device: str = "cpu",
                 cfg_overrides: dict | None = None):
        self.privileged, self.device = privileged, device
        self.cfg_overrides = cfg_overrides or {}
        self._build(system)

    def _build(self, system):
        self.system = system
        cfg = replace(EnvConfig(**SYSTEMS[_KEY[system]]["cfg"]), **self.cfg_overrides)
        self.world = World(cfg, self.device)
        self.vec = VecEnv(self.world)
        self._splits = {}
        if spaces is not None:
            V, nb, m = cfg.max_veh, self.world.gd.n_bus, self.world.rd.n_link
            from .env import BUS_F, GLOB_F, LINK_F, VEH_F
            d = V * VEH_F + nb * BUS_F + m * LINK_F + GLOB_F
            self.observation_space = spaces.Box(-np.inf, np.inf, shape=(d,), dtype=np.float32)
            self.action_space = spaces.Dict({"dest": spaces.MultiDiscrete([7] * V), "level": spaces.MultiDiscrete([3] * V)})

    def _split(self, split):
        if split not in self._splits:
            self._splits[split] = S.load_npz(ROOT / "data" / "scenarios" / self.system / f"{split}.npz", self.device)
        return self._splits[split]

    def reset(self, seed=None, options=None):
        """options: system (switches the coupled system), split (val / test / shift, default test), index (scenario
        index, default drawn from seed), fleet (fleet size, default 12 as in the evaluation protocol)."""
        o = dict(options or {})
        if o.get("system", self.system) != self.system:
            self._build(o["system"])
        sc = self._split(o.get("split", "test"))
        n = sc["n_veh"].shape[0]
        idx = o.get("index")
        if idx is None:
            idx = int(np.random.default_rng(seed).integers(0, n))
        one = S.subset(sc, slice(idx, idx + 1))
        one = S.override(one, n_veh=int(o.get("fleet", 12)))
        self.scenario_index = idx
        obs = self.vec.reset(one)
        self.ret = 0.0
        return obs[0].cpu().numpy().astype(np.float32), self._info()

    def _info(self):
        info = {"t": self.vec.t, "can_act": self.vec.can_act()[0].cpu().numpy(), "scenario_index": self.scenario_index}
        if self.privileged:
            h = self.vec.hidden()
            info["privileged"] = {"bus_out": h["bus_out"][0].cpu().numpy().astype(bool),
                                  "link_blocked": h["link_blocked"][0].cpu().numpy().astype(bool),
                                  "fac_remaining_min": (h["fac_rem"][0] * 120.0).cpu().numpy(),
                                  "demand_mult": float(self.vec.s["demand_mult"][0])}
        return info

    def step(self, action):
        dest = torch.as_tensor(np.asarray(action["dest"]), dtype=torch.long, device=self.device).view(1, -1)
        level = torch.as_tensor(np.asarray(action["level"]), dtype=torch.long, device=self.device).view(1, -1)
        obs, r, done, _ = self.vec.step(dest, level)
        self.ret += float(r[0])
        terminated = bool(done if isinstance(done, bool) else done.all())
        info = self._info()
        if terminated:
            info["episode"] = {k: (v[0].detach().cpu().numpy() if v[0].dim() else float(v[0]))
                               for k, v in self.vec.episode_metrics().items()}
            info["episode"]["return"] = self.ret
        return obs[0].cpu().numpy().astype(np.float32), float(r[0]), terminated, False, info
