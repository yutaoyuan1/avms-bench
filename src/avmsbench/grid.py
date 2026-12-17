"""IEEE 33-bus radial feeder (pandapower case33bw) and batched LinDistFlow.

Conventions
- Buses 0..32, bus 0 is the substation (slack, u=1.0).
- Line l (0..31) feeds bus l+1 from its parent bus.  Faulting line l
  de-energises every bus in the subtree of bus l+1.
- Tie lines (out of service in case33bw) are not used in the main case.
- LinDistFlow in matrix form on a tree:  u_j = u_root - 2 sum_k (Rc[j,k] p_k + Xc[j,k] q_k)
  where Rc[j,k] is the resistance of the common path root->j and root->k (pu)
  and p,q are net nodal loads (pu).  For an island rooted at bus r (grid-forming
  reference at 1.0 pu, balanced so the root carries no flow) the same formula holds
  with Rc - Rpath[r] restricted to buses of the island.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class GridData:
    n_bus: int
    parent: np.ndarray        # [n_bus], parent[0] = -1
    r_pu: np.ndarray          # [n_bus] resistance of line feeding bus j (0 for bus 0)
    x_pu: np.ndarray
    p_load_kw: np.ndarray     # nominal load
    q_load_kvar: np.ndarray
    depth: np.ndarray
    anc_line: np.ndarray      # [n_bus, n_bus]  anc_line[j, m]=1 if line feeding bus m is on path root->j (m>=1)
    Rc: np.ndarray            # [n_bus, n_bus] common path resistance (pu)
    Xc: np.ndarray
    coords: np.ndarray        # [n_bus, 2]
    base_kva: float
    v_kv: float
    ties: list                # (from, to, r_pu, x_pu) of tie lines (unused in main case)


def load_case33(base_mva: float = 1.0) -> GridData:
    cache = ROOT / "data" / "processed" / "case33.json"
    if cache.exists():
        d = json.loads(cache.read_text())
    else:
        import pandapower.networks as pn
        net = pn.case33bw()
        vkv = float(net.bus.vn_kv.iloc[0])
        zb = vkv ** 2 / base_mva
        n = len(net.bus)
        parent = [-1] * n
        r = [0.0] * n
        x = [0.0] * n
        ties = []
        for _, ln in net.line.iterrows():
            f, t = int(ln.from_bus), int(ln.to_bus)
            rp = ln.r_ohm_per_km * ln.length_km / zb
            xp = ln.x_ohm_per_km * ln.length_km / zb
            if not ln.in_service:
                ties.append((f, t, rp, xp))
                continue
            parent[t] = f
            r[t] = rp
            x[t] = xp
        p = np.zeros(n); q = np.zeros(n)
        for _, ld in net.load.iterrows():
            p[int(ld.bus)] += ld.p_mw * 1000
            q[int(ld.bus)] += ld.q_mvar * 1000
        coords = []
        for g in net.bus.geo:
            coords.append(json.loads(g)["coordinates"] if isinstance(g, str) else [0.0, 0.0])
        d = dict(parent=parent, r=r, x=x, p=p.tolist(), q=q.tolist(), coords=coords,
                 base_kva=base_mva * 1000, v_kv=vkv, ties=ties)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(d))
    return _build(d)


def tree_layout(parent) -> np.ndarray:
    """Deterministic 2-D layout of a radial feeder: x = depth, y = leaf order (used when no coordinates exist)."""
    n = len(parent)
    ch = [[] for _ in range(n)]
    for j in range(1, n):
        ch[parent[j]].append(j)
    xy = np.zeros((n, 2))
    nxt = [0.0]

    def place(b, dep):
        xy[b, 0] = dep
        if not ch[b]:
            xy[b, 1] = nxt[0]; nxt[0] += 1.0
        else:
            for c in ch[b]:
                place(c, dep + 1)
            xy[b, 1] = np.mean([xy[c, 1] for c in ch[b]])
    import sys
    sys.setrecursionlimit(10000)
    place(0, 0)
    return xy


def load_ieee69(base_mva: float = 1.0) -> GridData:
    """IEEE 69-bus feeder from data/processed/ieee69.json (MATPOWER case69, ohm values), same per-unit base as case33."""
    d = json.loads((ROOT / "data" / "processed" / "ieee69.json").read_text())
    n = len(d["buses"])
    zb = d["base_kv"] ** 2 / base_mva
    parent = [-1] * n; r = [0.0] * n; x = [0.0] * n
    for ln in d["lines"]:
        f, t = int(ln["from_bus"]), int(ln["to_bus"])
        assert parent[t] == -1
        parent[t] = f; r[t] = ln["r_ohm"] / zb; x[t] = ln["x_ohm"] / zb
    p = [b["p_kw"] for b in d["buses"]]; q = [b["q_kvar"] for b in d["buses"]]
    coords = tree_layout(np.array(parent)).tolist()
    return _build(dict(parent=parent, r=r, x=x, p=p, q=q, coords=coords, base_kva=base_mva * 1000,
                       v_kv=d["base_kv"], ties=[]))


def load_grid(name: str = "case33") -> GridData:
    return load_ieee69() if name == "ieee69" else load_case33()


def _build(d) -> GridData:
    parent = np.array(d["parent"], dtype=int)
    n = len(parent)
    r = np.array(d["r"]); x = np.array(d["x"])
    depth = np.zeros(n, dtype=int)
    anc = np.zeros((n, n))
    for j in range(1, n):
        m = j
        while m > 0:
            anc[j, m] = 1.0
            m = parent[m]
        depth[j] = int(anc[j].sum())
    # common path resistance: sum over lines m on both paths
    Rc = (anc * r[None, :]) @ anc.T
    Xc = (anc * x[None, :]) @ anc.T
    return GridData(n_bus=n, parent=parent, r_pu=r, x_pu=x, p_load_kw=np.array(d["p"]),
                    q_load_kvar=np.array(d["q"]), depth=depth, anc_line=anc, Rc=Rc, Xc=Xc,
                    coords=np.array(d["coords"], dtype=float), base_kva=float(d["base_kva"]),
                    v_kv=float(d["v_kv"]), ties=d["ties"])


class TorchGrid:
    """Batched topology and LinDistFlow on a device."""

    def __init__(self, g: GridData, device="cpu"):
        self.g = g
        self.n = g.n_bus
        dev = device
        f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
        self.anc = f(g.anc_line)                 # [n, n]
        self.depth = f(g.depth)
        self.Rc = f(g.Rc); self.Xc = f(g.Xc)
        self.Rpath = torch.diagonal(self.Rc).clone()
        self.Xpath = torch.diagonal(self.Xc).clone()
        self.p_kw = f(g.p_load_kw); self.q_kvar = f(g.q_load_kvar)
        self.base_kva = g.base_kva
        self.device = dev

    def component_root(self, line_fault: torch.Tensor) -> torch.Tensor:
        """line_fault: [B, n] bool, index m = line feeding bus m (m=0 unused).
        Returns [B, n] long: root bus of the component each bus belongs to (0 = substation)."""
        lf = line_fault.float()
        lf[:, 0] = 0
        score = self.anc.unsqueeze(0) * (lf * self.depth).unsqueeze(1)  # [B, j, m]
        best = score.argmax(dim=2)
        has = score.amax(dim=2) > 0
        return torch.where(has, best, torch.zeros_like(best))

    def voltages(self, root: torch.Tensor, p_net_kw: torch.Tensor, q_net_kvar: torch.Tensor) -> torch.Tensor:
        """LinDistFlow squared voltages u [B, n].
        root: [B, n] component roots, p/q net nodal load (load minus injection) in kW/kvar,
        must already be zero for buses that are de-energised and unserved."""
        p = p_net_kw / self.base_kva
        q = q_net_kvar / self.base_kva
        same = (root.unsqueeze(2) == root.unsqueeze(1)).float()  # [B, j, k]
        Rr = self.Rpath[root]  # [B, n] path resistance of each bus's component root
        Xr = self.Xpath[root]
        Reff = (self.Rc.unsqueeze(0) - Rr.unsqueeze(2)) * same
        Xeff = (self.Xc.unsqueeze(0) - Xr.unsqueeze(2)) * same
        u = 1.0 - 2.0 * (torch.einsum("bjk,bk->bj", Reff, p) + torch.einsum("bjk,bk->bj", Xeff, q))
        return u
