"""Offline episode dataset (chunks written by scripts/gen_data.py), memory-mapped."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .utils_standalone import encode_actions, permute_slots

KEYS = ["obs", "dest", "level", "reward", "can_act", "present", "link_blocked", "bus_out", "fac_rem", "served_kw"]


def load_chunk(f):
    """One trajectory chunk: a release folder chunk_XXX/ of .npy arrays (memory-mapped) or a torch chunk_XXX.pt."""
    f = Path(f)
    if f.is_dir():
        d = {p.stem: torch.from_numpy(np.load(p, mmap_mode="r")) for p in sorted(f.glob("*.npy"))}
    else:
        d = torch.load(f, mmap=True, weights_only=True)
    return d


def chunk_files(dirs):
    files = []
    for d in dirs:
        files += sorted(p for p in Path(d).glob("chunk_*") if p.is_dir() or p.suffix == ".pt")
    return files


class EpisodeData:
    """indices: optional global episode indices (order of the chunks, then rows) to restrict the data to a subset
    (learning-curve experiments); the sampling stream is the same as for the full data."""

    def __init__(self, dirs, frac: float = 1.0, seed: int = 0, extra_files=(), indices=None):
        files = chunk_files(dirs)
        files += [Path(f) for f in extra_files]
        self.chunks = []
        for f in files:
            d = load_chunk(f)
            ch = {k: d[k] for k in KEYS}
            n = ch["obs"].shape[0]
            ch["kind"] = d["kind"].long() if "kind" in d else torch.full((n,), 3, dtype=torch.long)  # 3 = online
            self.chunks.append(ch)
        sizes = np.array([c["obs"].shape[0] for c in self.chunks])
        rng = np.random.default_rng(seed)
        # index list (chunk, row), optionally subsampled
        idx = [(ci, r) for ci, n in enumerate(sizes) for r in range(n)]
        if frac < 1.0:
            sel = rng.choice(len(idx), size=max(1, int(len(idx) * frac)), replace=False)
            idx = [idx[i] for i in sorted(sel)]
        if indices is not None:
            idx = [idx[i] for i in sorted(int(i) for i in indices)]
        self.idx = np.array(idx)
        self.rng = rng
        self.n = len(self.idx)

    def sample(self, B, device, shuffle_slots=True):
        sel = self.idx[self.rng.integers(0, self.n, size=B)]
        parts = {k: [] for k in KEYS + ["kind"]}
        # group by chunk for efficient mmap reads
        for ci in np.unique(sel[:, 0]):
            rows = torch.as_tensor(np.sort(sel[sel[:, 0] == ci, 1]))
            for k in KEYS + ["kind"]:
                parts[k].append(self.chunks[ci][k][rows])
        b = {k: torch.cat(v, 0).to(device, non_blocking=True) for k, v in parts.items()}
        return prepare(b, shuffle_slots, self.rng)


def prepare(b, shuffle_slots=False, rng=None):
    obs = b["obs"].float()
    dest, level, mask, present = b["dest"].long(), b["level"].long(), b["can_act"], b["present"]
    B, V = present.shape
    if shuffle_slots:
        perm = torch.argsort(torch.rand(B, V, device=obs.device), dim=1)
        obs, dest, level, mask, present = permute_slots(obs, dest, level, mask, present, perm)
    act = encode_actions(dest, level, mask[:, :-1])
    return dict(obs=obs, act=act, dest=dest, level=level, reward=b["reward"].float(), link=b["link_blocked"].float(),
                bus=b["bus_out"].float(), fac=b["fac_rem"].float(), served=b["served_kw"].float(), mask=mask,
                present=present, kind=b.get("kind"))
