"""Compare a release trajectory chunk folder with a torch chunk file of the research code, array by array.
python tests/compare_trajectories.py <chunk_dir> <chunk.pt>"""
import sys
from pathlib import Path

import numpy as np
import torch


def compare(new_dir, old_pt):
    old = torch.load(old_pt, mmap=True, weights_only=True)
    res = {}
    for k, v in old.items():
        p = Path(new_dir) / f"{k}.npy"
        if not p.exists():
            res[k] = "MISSING"; continue
        a = np.load(p, mmap_mode="r"); b = v.numpy()
        if a.shape != b.shape or a.dtype != b.dtype:
            res[k] = f"SHAPE/DTYPE {a.shape} {a.dtype} vs {b.shape} {b.dtype}"
        elif np.array_equal(a, b):
            res[k] = "IDENTICAL"
        else:
            d = np.abs(a.astype(np.float64) - b.astype(np.float64))
            res[k] = f"DIFF max_abs={d.max():.3g} n_diff={(d > 0).sum()}"
    return res


if __name__ == "__main__":
    r = compare(sys.argv[1], sys.argv[2])
    for k, v in r.items():
        print(f"{k:14s} {v}")
    print("ALL IDENTICAL" if all(v == "IDENTICAL" for v in r.values()) else "NOT IDENTICAL")
