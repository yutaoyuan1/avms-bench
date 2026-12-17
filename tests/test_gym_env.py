"""One greedy episode through the gym wrapper gives the same wENS as scripts/evaluate.py (System 1, test, 12 AVs).
Run: python tests/test_gym_env.py   (CPU)"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from avmsbench.baselines.greedy import Greedy  # noqa: E402
from avmsbench.gym_env import AVMSEnv  # noqa: E402


def test_greedy_matches_reference():
    ref = json.loads((ROOT / "tests" / "smoke_reference.json").read_text())["cpu"]["greedy"]
    env = AVMSEnv("ieee33_siouxfalls", privileged=True, device="cpu")
    for idx in range(len(ref)):
        obs, info = env.reset(options={"split": "test", "index": idx})
        assert "privileged" in info and obs.shape == (1134,)
        pol = Greedy(env.vec)
        done = False
        while not done:
            d, l = pol.act()
            obs, r, done, trunc, info = env.step({"dest": d[0].numpy(), "level": l[0].numpy()})
        w = float(info["episode"]["wens"])
        assert abs(w - ref[idx]) <= 1e-3, (idx, w, ref[idx])
        print(f"scenario {idx}: wENS {w:.4f} (evaluate.py {ref[idx]:.4f})")
    assert "privileged" not in AVMSEnv("ieee33_siouxfalls").reset(options={"index": 0})[1]


if __name__ == "__main__":
    test_greedy_matches_reference()
    print("PASS")
