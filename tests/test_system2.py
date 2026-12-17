"""E9: system 2 (IEEE 69 + Eastern Massachusetts) builds, steps, and keeps the system-1 config hash unchanged."""
import torch

from avmsbench.config import SYSTEMS, EnvConfig
from avmsbench.env import VecEnv
from avmsbench.world import World
from avmsbench import scenarios as S


def test_s1_hash_unchanged():
    assert EnvConfig().hash() == "26cada6789"


def test_s2_env_steps():
    cfg = EnvConfig(**SYSTEMS["s2"]["cfg"])
    w = World(cfg, "cpu")
    assert w.gd.n_bus == 69 and w.rd.n_link == 258 and w.rd.n_node == 74
    env = VecEnv(w)
    sc = S.generate(w, 4, 123)
    obs = env.reset({k: torch.as_tensor(v) if not torch.is_tensor(v) else v for k, v in S.to_torch(sc).items()}) \
        if hasattr(S, "to_torch") else env.reset(sc)
    assert env.obs_dim == 24 * 23 + 69 * 6 + 258 * 5 + 4
    for _ in range(cfg.T):
        d = torch.full((env.B, env.V), 5, dtype=torch.long); l = torch.zeros_like(d)
        obs, r, done, info = env.step(d, l)
    m = env.episode_metrics()
    assert torch.isfinite(m["wens"]).all() and (m["wens"] >= 0).all()
