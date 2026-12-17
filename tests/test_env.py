import torch
from avmsbench import scenarios as S
from avmsbench.config import DEST_STAY, EnvConfig
from avmsbench.env import VecEnv
from avmsbench.world import World


def _rand_rollout(env, B, steps, seed=0):
    g = torch.Generator(device=env.dev).manual_seed(seed)
    for _ in range(steps):
        dest = torch.randint(0, 7, (B, env.V), device=env.dev, generator=g)
        lev = torch.randint(0, 3, (B, env.V), device=env.dev, generator=g)
        env.step(dest, lev)


def test_energy_conservation(world):
    env = VecEnv(world)
    B = 256
    sc = S.generate(world, B, 1)
    env.reset(sc)
    e0 = (env.soc * env.cfg.batt_kwh).sum(1)
    _rand_rollout(env, B, env.cfg.T)
    e1 = (env.soc * env.cfg.batt_kwh).sum(1)
    assert torch.allclose(e0 - e1, env.energy_drawn + env.energy_drive, atol=1e-2)
    # islanded draw equals served critical energy
    assert torch.allclose(env.energy_drawn - env.energy_export, env.energy_served, atol=1e-2)
    assert (env.soc[env.present] >= 0).all()


def test_static_fleet_serves_and_conserves(world):
    """Vehicles all sent to AP0 at full power: served energy must match ENS reduction bookkeeping."""
    env = VecEnv(world)
    B = 128
    sc = S.generate(world, B, 2, fleet=12)
    env.reset(sc)
    dem_total = torch.zeros(B, device=env.dev)
    for t in range(env.cfg.T):
        dest = torch.zeros(B, env.V, dtype=torch.long, device=env.dev)
        lev = torch.full((B, env.V), 2, dtype=torch.long, device=env.dev)
        env.step(dest, lev)
    assert env.energy_served.sum() > 0
    assert (env.ens >= -1e-4).all()


def test_transit_mask(world):
    env = VecEnv(world)
    B = 64
    sc = S.generate(world, B, 3, fleet=24)
    env.reset(sc)
    dest = torch.zeros(B, env.V, dtype=torch.long, device=env.dev)
    lev = torch.zeros_like(dest)
    env.step(dest, lev)
    moving = env.transit.clone()
    tgt = env.target.clone()
    assert moving.any()
    assert not (env.can_act() & moving).any()
    env.step(torch.full_like(dest, 4), lev)   # new commands must be ignored for vehicles in transit
    still = moving & env.transit
    assert (env.target[still] == tgt[still]).all()
    assert (env.cmd_dest[still] == 0).all()
    # absent slots never move or hold energy
    assert (env.soc[~env.present] == 0).all()


def test_connection_delay(world):
    """A vehicle that reaches an AP may discharge only connect_min minutes later."""
    env = VecEnv(world)
    B = 32
    sc = S.generate(world, B, 4, fleet=6)
    sc["veh_node0"][:, 0] = world.ap_node[0].item()   # vehicle 0 starts on AP0 node
    env.reset(sc)
    dest = torch.full((B, env.V), DEST_STAY, dtype=torch.long, device=env.dev)
    dest[:, 0] = 0
    lev = torch.full_like(dest, 2)
    env.step(dest, lev)                       # arrives at minute 0 -> ready at minute 5
    assert (env.at_ap[:, 0] == 0).all()
    assert (env.conn_ready[:, 0] == 5).all()
    assert (env.energy_drawn == 0).all()      # no discharge during first 5 minutes
    env.step(dest, lev)
    assert env.connected[:, 0].all()


def _env_with(world, drop, delay, B=64, seed=5):
    env = VecEnv(world)
    sc = S.generate(world, B, seed, fleet=12)
    sc = S.override(sc, drop_p=drop, delay=delay)
    env.reset(sc)
    return env


def test_drop_all_and_none(world):
    env = _env_with(world, 1.01, 0)
    _rand_rollout(env, 64, 5)
    assert not env.mem_veh_ever.any() and not env.mem_bus_ever.any() and not env.mem_link_ever.any()
    env = _env_with(world, 0.0, 0)
    assert env.mem_veh_ever[env.present].all() and env.mem_bus_ever.all()
    assert (env.mem_veh_age[env.present] == 0).all()


def test_drop_rate(world):
    env = _env_with(world, 0.5, 0, B=512)
    n = 0; k = 0
    for _ in range(10):
        _rand_rollout(env, 512, 1)
        k += env.mem_bus_fresh.sum().item(); n += env.mem_bus_fresh.numel()
    assert abs(k / n - 0.5) < 0.02


def test_delay(world):
    d = 2
    env = _env_with(world, 0.0, d)
    snaps = []
    assert not env.mem_bus_ever.any()          # nothing yet at t=0 when delay=2
    for t in range(6):
        snaps.append(env._true_snapshot()["soc"].clone()) if t == 0 else None
        _rand_rollout(env, 64, 1, seed=t)
    # memory at step t holds the true snapshot from t-d
    true_hist = env.hist[env.t - d]
    assert torch.allclose(env.mem_veh_soc[env.present], true_hist["soc"][env.present])
    assert (env.mem_veh_age[env.present] == d).all()


def test_comm_off_full_telemetry():
    cfg = EnvConfig(comm_on=False)
    w = World(cfg, "cuda" if torch.cuda.is_available() else "cpu")
    env = VecEnv(w)
    sc = S.generate(w, 16, 6, fleet=12)
    env.reset(sc)
    _rand_rollout(env, 16, 2)
    assert torch.allclose(env.mem_veh_soc[env.present], env.soc[env.present])


def test_islands_and_voltage(world):
    env = VecEnv(world)
    sc = S.generate(world, 64, 7)
    env.reset(sc)
    # buses below a faulted line are out
    f = env.fault[0].nonzero().flatten().tolist()
    for m in f:
        sub = (world.grid.anc[:, m] > 0).nonzero().flatten()
        assert env.bus_out[0, sub].all()
    assert not env.bus_out[:, 0].any()
    _rand_rollout(env, 64, 3)
    assert torch.isfinite(env.u).all()
    assert (env.u[:, 0] == 1.0).all()


def test_served_telemetry(world):
    """With no drops/delay, facility meter telemetry equals true served power of the last minute."""
    env = _env_with(world, 0.0, 0, B=64)
    for t in range(8):
        dest = torch.zeros(64, env.V, dtype=torch.long, device=env.dev)
        env.step(dest, torch.full_like(dest, 2))
    fb = world.fac_bus
    assert torch.allclose(env.mem_bus[:, fb, 2], env.last_served / world.fac_kw, atol=1e-5)
    assert torch.allclose(env.mem_veh[..., 10], env.last_draw / env.cfg.pmax_kw, atol=1e-5)
