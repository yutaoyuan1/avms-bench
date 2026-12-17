"""Scenario generator.  A scenario fixes every random quantity of an episode, including the
in-episode random streams (packet drops, link probes, stalls), so all methods see common random numbers."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from .config import EnvConfig

KEYS = ["n_veh", "veh_node0", "soc0", "line_fault", "repair", "link_closed", "odd_closed",
        "demand_mult", "load_factor", "crit_mult", "drop_p", "delay", "u_drop", "u_probe", "u_stall"]


def lognormal_params(mean, sigma):
    return np.log(mean) - sigma ** 2 / 2, sigma


def generate(world, n: int, seed: int, kind: str = "train", fleet: int | None = None,
             cfg: EnvConfig | None = None) -> dict:
    cfg = cfg or world.cfg
    rng = np.random.default_rng(seed)
    V, T, m, nb, nn = cfg.max_veh, cfg.T, world.rd.n_link, world.gd.n_bus, world.rd.n_node
    anc = world.gd.anc_line
    fb = list(cfg.fac_bus)
    out = {}
    if fleet is None:
        out["n_veh"] = rng.integers(cfg.fleet_min, cfg.fleet_max + 1, size=n)
    else:
        out["n_veh"] = np.full(n, fleet)
    out["veh_node0"] = rng.integers(0, nn, size=(n, V))
    out["soc0"] = rng.uniform(cfg.soc0_lo, cfg.soc0_hi, size=(n, V))
    # faults: 1..3 lines (line m feeds bus m, m=1..32); resample until >=1 critical facility is out
    lf = np.zeros((n, nb), dtype=bool)
    rep = np.full((n, nb), 1e9)
    mu, sg = lognormal_params(cfg.repair_mean_min, cfg.repair_sigma)
    for i in range(n):
        while True:
            k = rng.integers(cfg.n_fault_lo, cfg.n_fault_hi + 1)
            lines = rng.choice(np.arange(1, nb), size=k, replace=False)
            f = np.zeros(nb, dtype=bool); f[lines] = True
            if (anc[fb][:, f].sum(1) > 0).any():
                break
        lf[i] = f
        rep[i, lines] = rng.lognormal(mu, sg, size=k)
    out["line_fault"] = lf
    out["repair"] = rep
    # road closures by undirected pair
    P = world.n_pair
    pair_of = world.pair_of.cpu().numpy()
    closed_pair = np.zeros((n, P), dtype=bool)
    if kind == "shift":
        xy = world.road_xy
        mid = np.array([(xy[a] + xy[b]) / 2 for a, b in world.pair_keys])
        for i in range(n):
            c = xy[rng.integers(0, nn)]
            frac = rng.uniform(0.15, 0.30)
            K = max(1, int(round(frac * P)))
            order = np.argsort(((mid - c) ** 2).sum(1))
            closed_pair[i, order[:K]] = True
    else:
        frac = rng.uniform(cfg.closure_lo, cfg.closure_hi, size=n)
        closed_pair = rng.uniform(size=(n, P)) < frac[:, None]
    odd_pair = (rng.uniform(size=(n, P)) < cfg.odd_frac) & ~closed_pair
    out["link_closed"] = closed_pair[:, pair_of]
    out["odd_closed"] = odd_pair[:, pair_of]
    out["demand_mult"] = rng.uniform(cfg.demand_mult_lo, cfg.demand_mult_hi, size=n)
    out["load_factor"] = rng.uniform(cfg.load_factor_lo, cfg.load_factor_hi, size=n)
    out["crit_mult"] = rng.uniform(cfg.crit_mult_lo, cfg.crit_mult_hi, size=(n, len(fb)))
    if kind == "shift":
        out["drop_p"] = rng.uniform(0.7, 0.8, size=n)
    else:
        out["drop_p"] = rng.uniform(cfg.drop_lo, cfg.drop_hi, size=n)
    out["delay"] = rng.integers(cfg.delay_lo, cfg.delay_hi + 1, size=n)
    out["u_drop"] = rng.uniform(size=(n, T + 1, V + nb + m)).astype(np.float32)
    out["u_probe"] = rng.uniform(size=(n, T + 1, m)).astype(np.float32)
    out["u_stall"] = rng.uniform(size=(n, T * cfg.dt_min, V)).astype(np.float32)
    return to_torch(out)


def to_torch(d, device="cpu"):
    res = {}
    for k, v in d.items():
        v = np.asarray(v)
        if v.dtype == bool:
            res[k] = torch.as_tensor(v, device=device)
        elif np.issubdtype(v.dtype, np.integer):
            res[k] = torch.as_tensor(v, dtype=torch.long, device=device)
        else:
            res[k] = torch.as_tensor(v, dtype=torch.float32, device=device)
    return res


def subset(s: dict, idx) -> dict:
    return {k: v[idx] for k, v in s.items()}


def to_device(s: dict, device) -> dict:
    return {k: v.to(device) for k, v in s.items()}


def override(s: dict, **kw) -> dict:
    """Return a shallow copy with some fields replaced (e.g. drop_p sweep, fleet size)."""
    s2 = dict(s)
    for k, v in kw.items():
        if k == "n_veh":
            s2[k] = torch.full_like(s[k], int(v))
        elif k == "drop_p":
            s2[k] = torch.full_like(s[k], float(v))
        elif k == "delay":
            s2[k] = torch.full_like(s[k], int(v))
        else:
            s2[k] = v
    return s2


def save(s: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in s.items()}, path)


def load(path: Path, device="cpu") -> dict:
    return to_device(torch.load(path, weights_only=True), device)


def save_npz(s: dict, path: Path, **meta):
    """Release format: one array per scenario key (dtypes float32 / int64 / bool) plus metadata arrays."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrs = {k: s[k].cpu().numpy() for k in KEYS}
    arrs.update({k: np.asarray(v) for k, v in meta.items()})
    np.savez_compressed(path, **arrs)


def load_npz(path: Path, device="cpu") -> dict:
    with np.load(path) as z:
        return to_torch({k: z[k] for k in KEYS}, device)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
