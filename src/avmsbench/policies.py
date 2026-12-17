"""Policy factory used by evaluation scripts."""
from __future__ import annotations


class Noop:
    name = "noop"

    def __init__(self, env):
        self.env = env

    def reset(self):
        pass

    def act(self, obs=None):
        import torch
        from .config import DEST_STAY
        d = torch.full((self.env.B, self.env.V), DEST_STAY, dtype=torch.long, device=self.env.dev)
        return d, torch.zeros_like(d)


def make_policy(method, env, ckpt=None, pool=None, time_limit=10.0, seed=0, **opts):
    if method == "noop":
        return Noop(env)
    if method == "greedy":
        from .baselines.greedy import Greedy
        return Greedy(env)
    if method in ("milp_full", "milp_stale"):
        from .baselines.milp_policy import MilpPolicy
        return MilpPolicy(env, method.split("_")[1], pool, time_limit)
    if method == "milp_stale_corr":   # E7: MILP with hand-corrected parameters (travel-time factor, SOC bias)
        from .baselines.milp_policy import MilpPolicy
        return MilpPolicy(env, "stale", pool, time_limit, correct=True)
    if method == "gru_milp":
        from .baselines.milp_policy import MilpPolicy
        from .gru_filter import GRUEstimator
        return MilpPolicy(env, "filter", pool, time_limit, estimator=GRUEstimator.load(ckpt, env))
    if method == "gru_milp_ev":   # GRU estimates + conservative outage / BPR travel-time handling
        from .baselines.milp_policy import MilpPolicy
        from .gru_filter import GRUEVEstimator
        return MilpPolicy(env, "filter", pool, time_limit, estimator=GRUEVEstimator.load(ckpt, env, **opts))
    if method == "mappo":
        from .mappo import MappoPolicy
        return MappoPolicy.load(ckpt, env, **opts)
    raise ValueError(method)
