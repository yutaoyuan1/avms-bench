"""Evaluation framework: roll a policy over fixed scenario files and write per-scenario metrics + registry."""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import registry
from . import scenarios as S
from .config import EnvConfig, base_config, system_info
from .env import VecEnv
from .stats import bootstrap_ci, worst10_ci
from .world import World

ROOT = Path(__file__).resolve().parents[2]
SCEN_DIR = ROOT / "data" / "scenarios" / system_info()["name"]   # data/scenarios/<system>/<split>.npz

# named evaluation settings: env-config overrides and scenario overrides
SETTINGS = {
    "default": ({}, {}),
    # E6 autonomous-driving coupling configurations
    "e6_no_dark": ({"dark_on": False}, {}),
    "e6_no_odd": ({"odd_on": False}, {}),
    "e6_no_comm": ({"comm_on": False}, {}),
    "e6_human": ({"dispatch_delay_min": 15.0, "dark_on": False, "odd_on": False}, {}),
    "e6_all_off": ({"dark_on": False, "odd_on": False, "comm_on": False}, {}),
    # E7 model mismatch (design setting): travel times x1.3, reported SOC +5 points, line impedance +10 %
    "e7": ({"tt_mult": 1.3, "soc_obs_bias": 0.05, "imp_mult": 1.1}, {}),
}


def parse_setting(name: str):
    """'default', 'e6_*', 'drop0.3_delay2', 'fleet24', 'pmax30', 'stall0.4', 'dark1.5', ... combinable with '+'."""
    cfg_kw, scen_kw = {}, {}
    for part in name.split("+"):
        if part in SETTINGS:
            c, s = SETTINGS[part]
            cfg_kw.update(c); scen_kw.update(s)
        elif part.startswith("drop"):
            # dropX_delayY
            bits = part.split("_")
            scen_kw["drop_p"] = float(bits[0][4:])
            if len(bits) > 1:
                scen_kw["delay"] = int(bits[1][5:])
        elif part.startswith("delay"):
            scen_kw["delay"] = int(part[5:])
        elif part.startswith("fleet"):
            scen_kw["n_veh"] = int(part[5:])
        elif part.startswith("pmax"):
            cfg_kw["pmax_kw"] = float(part[4:])
        elif part.startswith("stall"):
            cfg_kw["stall_p"] = float(part[5:])
        elif part.startswith("ttmult"):
            scen_kw["tt_mult"] = float(part[6:])
        elif part.startswith("dark"):
            cfg_kw["dark_mult"] = float(part[4:])
        else:
            raise ValueError(f"unknown setting part {part}")
    return cfg_kw, scen_kw


def make_env(setting="default", device="cuda", base_cfg: EnvConfig | None = None):
    cfg_kw, scen_kw = parse_setting(setting)
    cfg = replace(base_cfg or base_config(), **cfg_kw)
    w = World(cfg, device)
    return VecEnv(w), scen_kw


def load_split(split: str, device="cpu"):
    """Scenario file data/scenarios/<system>/<split>.npz -> dict of torch tensors (the keys of scenarios.KEYS)."""
    return S.load_npz(SCEN_DIR / f"{split}.npz", device)


def apply_scen_overrides(sc, scen_kw, default_fleet=12):
    kw = dict(scen_kw)
    kw.setdefault("n_veh", default_fleet)
    tt_mult = kw.pop("tt_mult", None)
    sc = S.override(sc, **kw)
    if tt_mult is not None:
        sc = dict(sc)
        sc["tt_mult"] = torch.full_like(sc["demand_mult"], float(tt_mult))
    return sc


@torch.no_grad()
def rollout(env: VecEnv, policy, scen: dict, batch: int = 500, record_curve=False):
    """Returns dict of per-scenario numpy arrays."""
    n = scen["n_veh"].shape[0]
    out = {}
    lat = []
    for i0 in range(0, n, batch):
        sub = S.subset(scen, slice(i0, i0 + batch))
        obs = env.reset(sub)
        policy.reset()
        ret = torch.zeros(env.B, device=env.dev)
        for t in range(env.cfg.T):
            t0 = time.perf_counter()
            dest, level = policy.act(obs)
            if env.dev != "cpu" and torch.cuda.is_available():
                torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) / env.B)
            obs, r, done, info = env.step(dest, level)
            ret += r
        m = env.episode_metrics()
        m["ret"] = ret
        m["served_curve"] = env.served_curve
        for k, v in m.items():
            out.setdefault(k, []).append(v.detach().cpu().numpy())
    res = {k: np.concatenate(v, 0) for k, v in out.items()}
    res["latency_s_per_scen_step"] = np.array(lat)
    return res


def summarize(res: dict, extra_latency=None) -> dict:
    wm, wlo, whi = bootstrap_ci(res["wens"])
    em, elo, ehi = bootstrap_ci(res["ens"])
    w10, w10lo, w10hi = worst10_ci(res["wens"])
    e10, _, _ = worst10_ci(res["ens"], n_boot=200)
    fs = res["first_supply"]
    s = dict(n=int(len(res["wens"])), wens=wm, wens_ci=[wlo, whi], ens=em, ens_ci=[elo, ehi],
             wens_worst10=w10, wens_worst10_ci=[w10lo, w10hi], ens_worst10=e10,
             auc=float(res["auc"].mean()), first_supply_min=float(np.nanmean(fs)) if np.isfinite(fs).any() else None,
             frac_fac_never_supplied=float(np.isnan(fs).mean()),
             n_low=float(res["n_low"].mean()), viol=float(res["viol"].mean()), ret=float(res["ret"].mean()),
             latency_ms=float(np.mean(res["latency_s_per_scen_step"]) * 1000))
    if extra_latency is not None:
        s["solve_ms_mean"] = float(np.mean(extra_latency) * 1000)
        s["solve_ms_max"] = float(np.max(extra_latency) * 1000)
    return s


def save_and_register(exp_id, method, seed, res, summary, cfg: EnvConfig, setting, split, note="", system=None,
                      **extra):
    import os
    out_dir = Path(os.environ["AVMSBENCH_RAW_DIR"]) if os.environ.get("AVMSBENCH_RAW_DIR") else ROOT / "results" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{exp_id}.npz"
    np.savez_compressed(path, **res)
    return registry.append(exp_id=exp_id, method=method, system=system or system_info()["name"], seed=seed, config_hash=cfg.hash(),
                           metrics=summary, path=path.relative_to(ROOT) if path.is_relative_to(ROOT) else path, status="ok", note=note,
                           setting=setting, split=split, **extra)


def model_dims() -> dict:
    """Observation / label sizes of the current system (WMConfig, MappoConfig, GRUConfig overrides)."""
    from .env import BUS_F, GLOB_F, LINK_F, VEH_F
    cfg = base_config()
    w = World(cfg, "cpu")
    nb, m = w.gd.n_bus, w.rd.n_link
    return dict(obs_dim=cfg.max_veh * VEH_F + nb * BUS_F + m * LINK_F + GLOB_F, n_bus=nb, n_link=m)
