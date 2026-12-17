"""Road network (TNTP Sioux Falls) with BPR travel times and batched shortest paths."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
INF = 1e6


@dataclass
class RoadData:
    n_node: int
    n_link: int
    src: np.ndarray
    dst: np.ndarray
    fftt: np.ndarray      # free-flow time (minutes)
    cap: np.ndarray
    b: np.ndarray
    power: np.ndarray
    base_flow: np.ndarray
    coords: np.ndarray    # [n_node, 2]
    name: str


def spectral_layout(n, src, dst) -> np.ndarray:
    """Deterministic 2-D layout (Laplacian eigenvectors 2 and 3) for road networks without coordinates (EMA)."""
    A = np.zeros((n, n))
    A[src, dst] = 1; A[dst, src] = 1
    L = np.diag(A.sum(1)) - A
    w, v = np.linalg.eigh(L)
    xy = v[:, 1:3].copy()
    for k in range(2):                        # fix the sign convention
        if xy[np.argmax(np.abs(xy[:, k])), k] < 0:
            xy[:, k] *= -1
    return xy


def load_road(name: str = "siouxfalls", time_scale: float = 1.0) -> RoadData:
    p = ROOT / "data" / "processed" / f"{name}.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: the TNTP road networks are not redistributed, "
                                "create them with `python scripts/fetch_networks.py`")
    d = json.loads(p.read_text())
    links = d["links"]
    src = np.array([l["init_node"] for l in links], dtype=int)
    dst = np.array([l["term_node"] for l in links], dtype=int)
    g = lambda k, default=None: np.array([float(l.get(k, default)) for l in links])
    if all(n.get("x") is not None for n in d["nodes"]):
        coords = np.array([[n["x"], n["y"]] for n in d["nodes"]], dtype=float)
    else:
        coords = spectral_layout(len(d["nodes"]), src, dst)
    flow = np.array(d.get("base_flow", np.zeros(len(links))), dtype=float)
    return RoadData(n_node=len(d["nodes"]), n_link=len(links), src=src, dst=dst, fftt=g("free_flow_time") * time_scale,
                    cap=g("capacity"), b=g("b", 0.15), power=g("power", 4.0), base_flow=flow,
                    coords=coords, name=name)


def grid5x5() -> RoadData:
    """Fallback 5x5 grid road network (bidirectional), used in tests if TNTP not available."""
    n = 25
    src, dst = [], []
    for i in range(5):
        for j in range(5):
            u = i * 5 + j
            for di, dj in ((0, 1), (1, 0)):
                if i + di < 5 and j + dj < 5:
                    v = (i + di) * 5 + j + dj
                    src += [u, v]; dst += [v, u]
    m = len(src)
    coords = np.array([[j, i] for i in range(5) for j in range(5)], dtype=float)
    return RoadData(n_node=n, n_link=m, src=np.array(src), dst=np.array(dst), fftt=np.full(m, 4.0),
                    cap=np.full(m, 1000.0), b=np.full(m, 0.15), power=np.full(m, 4.0),
                    base_flow=np.full(m, 700.0), coords=coords, name="grid5x5")


class TorchRoad:
    def __init__(self, r: RoadData, device="cpu"):
        self.r = r
        self.n = r.n_node
        self.m = r.n_link
        f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
        self.src = torch.as_tensor(r.src, device=device)
        self.dst = torch.as_tensor(r.dst, device=device)
        self.fftt = f(r.fftt); self.cap = f(r.cap); self.b = f(r.b); self.pw = f(r.power)
        self.flow = f(r.base_flow)
        self.device = device
        # link index lookup [n, n] -> link id or -1
        lid = -torch.ones(self.n, self.n, dtype=torch.long, device=device)
        lid[self.src, self.dst] = torch.arange(self.m, device=device)
        self.link_id = lid

    def bpr(self, demand_mult: torch.Tensor) -> torch.Tensor:
        """[B] -> [B, m] congested travel time in minutes."""
        ratio = (self.flow.unsqueeze(0) * demand_mult.unsqueeze(1)) / self.cap.unsqueeze(0)
        return self.fftt.unsqueeze(0) * (1 + self.b.unsqueeze(0) * ratio.pow(self.pw.unsqueeze(0)))

    def shortest(self, link_tt: torch.Tensor):
        """link_tt [B, m] (INF for unusable).  Returns dist [B, n, n] and next hop [B, n, n] (long, -1 none)."""
        B = link_tt.shape[0]
        n = self.n
        dist = torch.full((B, n, n), INF, device=self.device)
        idx = torch.arange(n, device=self.device)
        dist[:, idx, idx] = 0.0
        dist[:, self.src, self.dst] = torch.minimum(dist[:, self.src, self.dst], link_tt)
        nxt = torch.full((B, n, n), -1, dtype=torch.long, device=self.device)
        ok = dist < INF / 2
        nxt = torch.where(ok, idx.view(1, 1, n).expand(B, n, n), nxt)
        nxt[:, idx, idx] = idx
        for k in range(n):
            via = dist[:, :, k:k + 1] + dist[:, k:k + 1, :]
            better = via < dist
            dist = torch.where(better, via, dist)
            nxt = torch.where(better, nxt[:, :, k:k + 1].expand(B, n, n), nxt)
        dist = torch.where(dist >= INF / 2, torch.full_like(dist, INF), dist)
        return dist, nxt
