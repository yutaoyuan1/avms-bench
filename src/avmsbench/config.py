"""Environment configuration.  All numbers are design settings (see docs/PLAN.md), not measurements."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field


@dataclass
class EnvConfig:
    T: int = 24                 # decision steps
    dt_min: int = 5             # minutes per decision step
    max_veh: int = 24           # vehicle slots
    fleet_min: int = 6
    fleet_max: int = 24
    batt_kwh: float = 80.0
    pmax_kw: float = 40.0
    soc_floor: float = 0.10     # physical discharge floor (reserve to drive back)
    soc_low: float = 0.20       # low-SOC threshold for penalty / safety metric
    soc0_lo: float = 0.4
    soc0_hi: float = 1.0
    drive_kw: float = 15.0      # traction energy use while moving (kWh per hour of driving)
    connect_min: int = 5        # grid-connection time after arrival (1 decision step)
    # grid
    fac_bus: tuple = (17, 32, 24)
    fac_weight: tuple = (3.0, 2.0, 1.0)
    fac_kw: tuple = (160.0, 120.0, 80.0)
    crit_mult_lo: float = 0.8
    crit_mult_hi: float = 1.2
    ap_bus: tuple = (16, 13, 31, 29, 23)
    n_fault_lo: int = 1
    n_fault_hi: int = 3
    repair_mean_min: float = 144.698  # lognormal mean, EAGLE-I fit (15 min - 24 h events), see data/processed/eaglei_fit.json
    repair_sigma: float = 1.0901      # lognormal sigma of log (EAGLE-I fit)
    load_factor_lo: float = 0.5
    load_factor_hi: float = 0.9
    v_min: float = 0.90
    v_max: float = 1.05
    # road
    road: str = "siouxfalls"
    grid: str = "case33"        # E9 second system: "ieee69"
    road_time_scale: float = 1.0  # free-flow time units -> minutes (E9: EMA hours, rescaled, see SYSTEMS)
    closure_lo: float = 0.05
    closure_hi: float = 0.25
    demand_mult_lo: float = 0.3
    demand_mult_hi: float = 0.8
    # AV coupling factors
    dispatch_delay_min: float = 0.0    # human-driven control: 15
    dark_on: bool = True
    dark_mult: float = 2.0
    stall_p: float = 0.2
    stall_min: float = 5.0
    odd_on: bool = True
    odd_frac: float = 0.20
    comm_on: bool = True
    drop_lo: float = 0.1
    drop_hi: float = 0.6
    delay_lo: int = 0
    delay_hi: int = 3
    probe_frac: float = 0.3     # fraction of links reporting speed per step
    # model-mismatch knobs (E7 / E8); defaults = no mismatch
    tt_mult: float = 1.0        # all travel times multiplied
    soc_obs_bias: float = 0.0   # additive bias of reported SOC
    imp_mult: float = 1.0       # line impedance multiplier
    # reward
    lam_soc: float = 1.0
    lam_v: float = 200.0

    def hash(self) -> str:
        d = asdict(self)
        # fields added for E9 are left out of the hash at their defaults, so system-1 hashes stay unchanged
        for k, v0 in (("grid", "case33"), ("road_time_scale", 1.0)):
            if d[k] == v0:
                d.pop(k)
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]

    def to_dict(self):
        return asdict(self)


DEST_STAY = 5
DEST_DEPOT = 6
N_DEST = 7
N_LEVEL = 3


# ---- systems.  Select with environment variable AVMSBENCH_SYSTEM: s1 / ieee33_siouxfalls (default) or s2 / ieee69_ema.
SYSTEMS = {
    "s1": dict(name="ieee33_siouxfalls", scen_dir="scenarios", cfg={}),
    # IEEE 69-bus (Baran & Wu) + Eastern Massachusetts (TNTP).  Facilities at the ends of the main feeder and of
    # the two longest laterals, access points one or two buses upstream / mid-lateral (design settings, D09).
    # EMA free-flow times are in hours; road_time_scale converts to minutes and rescales so that the mean
    # free-flow shortest-path time between road nodes equals Sioux Falls' (D09).
    "s2": dict(name="ieee69_ema", scen_dir="scenarios_s2",
               cfg=dict(grid="ieee69", road="ema", fac_bus=(26, 64, 45), ap_bus=(24, 60, 43, 14, 33),
                        road_time_scale=17.0560)),   # = 11.32971 / 0.664265 (mean free-flow shortest path SF / EMA)
}


def system_name() -> str:
    s = os.environ.get("AVMSBENCH_SYSTEM", "s1")
    return {v["name"]: k for k, v in SYSTEMS.items()}.get(s, s)


def system_info() -> dict:
    return SYSTEMS[system_name()]


def base_config(**kw) -> EnvConfig:
    return EnvConfig(**{**system_info()["cfg"], **kw})
