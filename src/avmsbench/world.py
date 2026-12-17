"""Static coupled system: feeder + road network + mappings (road node <-> bus, access points, depot)."""
from __future__ import annotations

import numpy as np
import torch

from .config import EnvConfig
from .grid import TorchGrid, load_grid
from .road import TorchRoad, grid5x5, load_road


def _norm(c):
    c = np.asarray(c, dtype=float)
    lo, hi = c.min(0), c.max(0)
    return (c - lo) / np.maximum(hi - lo, 1e-9)


class World:
    def __init__(self, cfg: EnvConfig, device="cpu"):
        self.cfg = cfg
        self.device = device
        self.gd = load_grid(cfg.grid)
        # release change: no silent fallback to the synthetic 5x5 grid when the TNTP network file is missing
        # (the research code fell back to it; the networks are now created by scripts/fetch_networks.py)
        self.rd = grid5x5() if cfg.road == "grid5x5" else load_road(cfg.road, cfg.road_time_scale)
        self.grid = TorchGrid(self.gd, device)
        if cfg.imp_mult != 1.0:
            self.grid.Rc = self.grid.Rc * cfg.imp_mult; self.grid.Xc = self.grid.Xc * cfg.imp_mult
            self.grid.Rpath = self.grid.Rpath * cfg.imp_mult; self.grid.Xpath = self.grid.Xpath * cfg.imp_mult
        self.road = TorchRoad(self.rd, device)
        rc = _norm(self.rd.coords)
        bc = _norm(self.gd.coords)
        self.road_xy = rc
        # access points: nearest unused road node to each AP bus
        used = set()
        ap_node = []
        for b in cfg.ap_bus:
            d = ((rc - bc[b]) ** 2).sum(1)
            for i in np.argsort(d):
                if int(i) not in used:
                    ap_node.append(int(i)); used.add(int(i)); break
        # depot: nearest unused road node to substation bus 0
        d = ((rc - bc[0]) ** 2).sum(1)
        depot = next(int(i) for i in np.argsort(d) if int(i) not in used)
        self.ap_node_np = np.array(ap_node)
        self.depot = depot
        # road node -> bus (nearest bus); AP nodes forced to their AP bus, depot to bus 0
        node_bus = np.array([int(np.argmin(((bc - rc[i]) ** 2).sum(1))) for i in range(self.rd.n_node)])
        for a, n in enumerate(ap_node):
            node_bus[n] = cfg.ap_bus[a]
        node_bus[depot] = 0
        self.node_bus_np = node_bus
        t = lambda a, dt=torch.long: torch.as_tensor(np.asarray(a), dtype=dt, device=device)
        self.ap_node = t(ap_node)
        self.ap_bus = t(cfg.ap_bus)
        self.fac_bus = t(cfg.fac_bus)
        self.fac_w = t(cfg.fac_weight, torch.float32)
        self.fac_kw = t(cfg.fac_kw, torch.float32)
        self.node_bus = t(node_bus)
        self.node_xy = t(rc, torch.float32)
        # node -> AP index or -1
        nap = -np.ones(self.rd.n_node, dtype=int)
        for a, n in enumerate(ap_node):
            nap[n] = a
        self.node_ap = t(nap)
        # undirected link pairs for closures
        pair_of = -np.ones(self.rd.n_link, dtype=int)
        pairs = {}
        for l, (s, d_) in enumerate(zip(self.rd.src, self.rd.dst)):
            key = (min(s, d_), max(s, d_))
            if key not in pairs:
                pairs[key] = len(pairs)
            pair_of[l] = pairs[key]
        self.n_pair = len(pairs)
        self.pair_of = t(pair_of)
        self.pair_keys = list(pairs.keys())
        # dest index -> node
        self.dest_node = torch.cat([self.ap_node, t([0, depot])])  # index 5 (STAY) placeholder
