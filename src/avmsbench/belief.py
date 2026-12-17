"""Dispatcher-side belief from the telemetry memory (what an operator with stale telemetry would assume).
Used by the greedy rule and the stale-telemetry MILP.  Uses only observed / dispatcher-known quantities."""
from __future__ import annotations

import torch

from .road import INF


def stale_belief(env, prior_dm: float = 1.2, tt_mult: float = 1.0, soc_bias: float = 0.0):
    """Return dict with believed vehicle node, soc, facility outage, link travel times, shortest paths."""
    w, c = env.w, env.cfg
    # vehicle position: last report, or the commanded target if a move command was issued after that report
    # and the vehicle is idle again (dispatcher knows its own commands and the idle flag)
    cmd_after = env.cmd_step >= env.mem_veh_step
    idle = ~env.transit
    node = torch.where(cmd_after & idle, env.target, env.mem_veh_node)
    soc = torch.where(env.mem_veh_ever, (env.mem_veh_soc - soc_bias).clamp(0, 1), torch.full_like(env.mem_veh_soc, 0.7))
    # facility outage: last report of the facility bus; never reported -> assume out
    fb = w.fac_bus
    fac_out = torch.where(env.mem_bus_ever[:, fb], env.mem_bus[:, fb, 0] < 0.5, torch.ones_like(env.mem_bus_ever[:, fb]))
    bus_out = torch.where(env.mem_bus_ever, env.mem_bus[..., 0] < 0.5, torch.ones_like(env.mem_bus_ever))
    # link travel time: reported speed if any, else nominal BPR at prior demand multiplier (dark if believed out)
    dm = torch.full((env.B,), prior_dm, device=env.dev)
    tt = w.road.bpr(dm) * tt_mult
    if c.dark_on:
        nd = bus_out.gather(1, w.node_bus.unsqueeze(0).expand(env.B, -1))
        dark = nd[:, w.road.src] | nd[:, w.road.dst]
        tt = torch.where(dark, tt * c.dark_mult, tt)
    rep = env.mem_link_ever & (env.mem_link > 0)
    tt = torch.where(rep, w.road.fftt.unsqueeze(0) / env.mem_link.clamp(min=1e-3), tt)
    blocked = env.mem_link_ever & (env.mem_link <= 0)
    if c.odd_on:
        blocked = blocked | env.s["odd_closed"]
    tt_use = torch.where(blocked, torch.full_like(tt, INF), tt)
    dist, nxt = w.road.shortest(tt_use)
    return dict(node=node, soc=soc, fac_out=fac_out, bus_out=bus_out, tt=tt_use, dist=dist)


def true_belief(env):
    """Complete information (oracle): true vehicle node (next node if on a link, plus remaining time), soc,
    outage, travel times."""
    w = env.w
    on = env.link >= 0
    node = torch.where(on, w.road.dst[env.link.clamp(min=0)], env.node)
    eta_extra = torch.where(on, env.rem.clamp(min=0), torch.zeros_like(env.rem))
    tt_use = torch.where(env.unusable, torch.full_like(env.tt, INF), env.tt)
    return dict(node=node, soc=env.soc, fac_out=env.fac_out, bus_out=env.bus_out, tt=tt_use, dist=env.dist,
                eta_extra=eta_extra)
