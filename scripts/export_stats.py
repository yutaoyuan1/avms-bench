"""Export per-scenario descriptive statistics of every split of both systems (dataset paper, Phase 5).

  python scripts/export_stats.py --out stats      # writes stats/scenarios.csv and stats/repairs.csv

scenarios.csv: split, system, scenario_id, seed, n_faults, n_unrepaired, repair_min_mean, mu, lambda_mean, drop_rate,
  delay_steps, frac_closed, frac_odd, n_dark_t0, n_fac_out_t0, fleet
  seed            split seed (val / test / shift) or chunk seed (train); scenario_id = index within the split
  n_unrepaired    failed lines whose raw repair draw exceeds the 120-minute episode (repair_after_episode)
  repair_min_mean mean raw (untruncated) repair draw over the failed lines, minutes
  mu              background travel-demand multiplier (demand_mult)
  lambda_mean     mean over the critical facilities of the facility load multiplier (crit_mult)
  frac_closed / frac_odd  share of directed links closed by damage / outside the ODD
  n_dark_t0       road intersections whose feeding bus is de-energised at t = 0 (signals dark)
  n_fac_out_t0    de-energised critical facilities at t = 0
  fleet           number of AVs of the scenario as stored (evaluation runs override it to 12)
repairs.csv: split, system, scenario_id, line_id, repair_min (raw draw), repaired_in_episode (repair_min <= 120)
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402

SYSTEMS = ("ieee33_siouxfalls", "ieee69_ema")


def t0_state(system, sc, device):
    """Dark intersections and de-energised facilities at t = 0, from the simulator's own reset."""
    import os
    os.environ["AVMSBENCH_SYSTEM"] = system
    import torch
    from avmsbench import scenarios as S
    from avmsbench.config import SYSTEMS as CFGS, EnvConfig
    from avmsbench.env import VecEnv
    from avmsbench.world import World
    key = {v["name"]: k for k, v in CFGS.items()}[system]
    w = World(EnvConfig(**CFGS[key]["cfg"]), device)
    env = VecEnv(w)
    n = sc["n_veh"].shape[0]
    dark, fac = [], []
    for i in range(0, n, 4096):
        part = S.to_device(S.subset(sc, slice(i, min(n, i + 4096))), device)
        if "u_drop" not in part:      # train.npz has no random streams; t = 0 state does not use them
            B, T, V, m, nb = part["n_veh"].shape[0], w.cfg.T, w.cfg.max_veh, w.rd.n_link, w.gd.n_bus
            part["u_drop"] = torch.ones(B, T + 1, V + nb + m, device=device)
            part["u_probe"] = torch.ones(B, T + 1, m, device=device)
            part["u_stall"] = torch.ones(B, T * w.cfg.dt_min, V, device=device)
        env.reset(part)
        node_dark = env.bus_out.gather(1, w.node_bus.unsqueeze(0).expand(env.B, -1))
        dark.append(node_dark.sum(1).cpu().numpy()); fac.append(env.fac_out.sum(1).cpu().numpy())
    return np.concatenate(dark), np.concatenate(fac)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    from avmsbench import scenarios as S
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cols = ["split", "system", "scenario_id", "seed", "n_faults", "n_unrepaired", "repair_min_mean", "mu", "lambda_mean",
            "drop_rate", "delay_steps", "frac_closed", "frac_odd", "n_dark_t0", "n_fac_out_t0", "fleet"]
    fs = open(out / "scenarios.csv", "w", newline=""); ws = csv.writer(fs); ws.writerow(cols)
    fr = open(out / "repairs.csv", "w", newline=""); wr = csv.writer(fr)
    wr.writerow(["split", "system", "scenario_id", "line_id", "repair_min", "repaired_in_episode"])
    for system in SYSTEMS:
        for split in ("train", "val", "test", "shift"):
            with np.load(ROOT / "data" / "scenarios" / system / f"{split}.npz") as zf:
                z = {k: zf[k] for k in zf.files}        # read every array once
            keys = [k for k in S.KEYS if k in z]
            sc = S.to_torch({k: z[k] for k in keys})
            ep = int(z["episode_minutes"])
            seed = z["chunk_seed"] if split == "train" else np.full(len(z["n_veh"]), int(z["split_seed"]))
            dark, fac = t0_state(system, sc, a.device)
            lf, rep = z["line_fault"], z["repair"].astype(np.float64)
            for i in range(len(z["n_veh"])):
                r = rep[i][lf[i]]
                ws.writerow([split, system, i, int(seed[i]), int(lf[i].sum()), int((r > ep).sum()), f"{r.mean():.4f}",
                             f"{z['demand_mult'][i]:.6f}", f"{z['crit_mult'][i].mean():.6f}", f"{z['drop_p'][i]:.6f}",
                             int(z["delay"][i]), f"{z['link_closed'][i].mean():.6f}", f"{z['odd_closed'][i].mean():.6f}",
                             int(dark[i]), int(fac[i]), int(z["n_veh"][i])])
                for l in np.flatnonzero(lf[i]):
                    wr.writerow([split, system, i, int(l), f"{rep[i, l]:.4f}", int(rep[i, l] <= ep)])
            print(system, split, len(z["n_veh"]), flush=True)
    fs.close(); fr.close()


if __name__ == "__main__":
    main()
