"""Generate the dataset files of one system: scenario files and logged trajectories with hidden-state labels.

  python scripts/generate_data.py --system ieee33_siouxfalls --what scenarios
  python scripts/generate_data.py --system ieee33_siouxfalls --what trajectories --splits val test shift
  python scripts/generate_data.py --system ieee33_siouxfalls --what trajectories --splits train   (GPU recommended)

Scenario files  data/scenarios/<system>/<split>.npz (+ <split>.csv with the scalar fields)
  val / test / shift: split seeds 1001 / 2002 / 3003; scenario k is the k-th draw of numpy default_rng(split seed).
  train: chunk c (8192 episodes) is drawn from default_rng(10000000 + c) on System 1 and default_rng(70000000 + c) on
  System 2.  repair holds the raw lognormal repair draw (minutes after t = 0, float32 as used by the simulator, 1e9
  for lines without a fault); nothing is truncated in the scenario files.  repair_after_episode marks faulted lines
  whose draw exceeds the 120-minute episode (episode_minutes): the simulator never repairs them within the episode,
  and the trajectory label fac_rem is capped at 120 minutes for them.  train.npz stores the hidden parameters of every training episode (the in-episode random streams u_drop,
  u_probe, u_stall are left out because of their size; they are regenerated from the chunk seed).
Trajectory files  data/trajectories/<system>/<split>/chunk_XXX/<key>.npy
  Behaviour policy: per episode random / greedy / noisy greedy (datagen.MixedBehaviour); probabilities 0.333 / 0.333 /
  0.334 for train (as the research gen_data.py) and 1/3 each for val / test / shift (as the research validation logs);
  torch.Generator seeded with the chunk seed (train) or 4242 / 4243 / 4244 (val / test / shift).  Each episode uses
  the fleet size stored in its scenario.
"""
import argparse
import csv
import json
import time
from pathlib import Path

from _setup import setup, system_arg

ROOT = setup(system_arg())

import numpy as np  # noqa: E402
import torch  # noqa: E402

from avmsbench import scenarios as S  # noqa: E402
from avmsbench.config import base_config, system_info  # noqa: E402
from avmsbench.datagen import MixedBehaviour, collect  # noqa: E402
from avmsbench.env import VecEnv  # noqa: E402
from avmsbench.world import World  # noqa: E402

TRAJ_ROOT = None
EVAL_SPLITS = {"val": (200, 1001, "train", 4242), "test": (500, 2002, "train", 4243), "shift": (200, 3003, "shift", 4244)}
TRAIN = {"s1": dict(episodes=200_000, seed0=10_000_000), "s2": dict(episodes=100_000, seed0=70_000_000)}
CHUNK = 8192
MIX_TRAIN = (0.333, 0.333, 0.334)      # scripts/gen_data.py of the research code (--mix default)
MIX_EVAL = (1 / 3, 1 / 3, 1 / 3)        # datagen.MixedBehaviour default, used for the logged validation episodes
SCALAR = ["n_veh", "demand_mult", "load_factor", "drop_p", "delay"]


def sysname():
    return system_info()["name"]


def train_info():
    return TRAIN["s1" if sysname() == "ieee33_siouxfalls" else "s2"]


def episode_minutes():
    c = base_config()
    return int(c.T * c.dt_min)


def repair_flags(sc):
    """Faulted lines whose raw repair draw is beyond the episode (not repaired within it)."""
    return (sc["line_fault"] & (sc["repair"] > episode_minutes())).numpy()


def write_csv(path, sc, split_seed, chunk=None):
    n = sc["n_veh"].shape[0]
    cols = ["index", "split_seed"] + (["chunk", "row"] if chunk is not None else []) + SCALAR + \
        [f"crit_mult_{f}" for f in range(sc["crit_mult"].shape[1])] + ["n_line_fault", "n_link_closed", "n_odd_closed",
                                                         "repair_min_mean_raw", "n_repair_after_episode"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(n):
            row = [i, int(split_seed[i]) if np.ndim(split_seed) else int(split_seed)]
            if chunk is not None:
                row += [int(chunk[i]), int(i - chunk[i] * CHUNK)]
            row += [int(sc[k][i]) if sc[k].dtype in (torch.long, torch.bool) else float(sc[k][i]) for k in SCALAR]
            row += [float(x) for x in sc["crit_mult"][i]]
            lf = sc["line_fault"][i]
            row += [int(lf.sum()), int(sc["link_closed"][i].sum()), int(sc["odd_closed"][i].sum()),
                    float(sc["repair"][i][lf].double().mean()), int((sc["repair"][i][lf] > episode_minutes()).sum())]
            w.writerow(row)


def scenarios(w, splits):
    d = ROOT / "data" / "scenarios" / sysname()
    for name in splits:
        t0 = time.time()
        if name == "train":
            ti = train_info()
            parts, chunk = [], []
            for c in range((ti["episodes"] + CHUNK - 1) // CHUNK):
                n = min(CHUNK, ti["episodes"] - c * CHUNK)
                sc = S.generate(w, n, ti["seed0"] + c, kind="train")
                parts.append({k: v for k, v in sc.items() if not k.startswith("u_")})
                chunk.append(np.full(n, c))
            sc = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
            chunk = np.concatenate(chunk)
            seeds = ti["seed0"] + chunk
            path = d / "train.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **{k: v.numpy() for k, v in sc.items()}, chunk=chunk, chunk_seed=seeds,
                                repair_after_episode=repair_flags(sc), episode_minutes=episode_minutes(),
                                row=np.arange(len(chunk)) - chunk * CHUNK)
            write_csv(d / "train.csv", sc, seeds, chunk)
        else:
            n, seed, kind, _ = EVAL_SPLITS[name]
            sc = S.generate(w, n, seed, kind=kind)
            S.save_npz(sc, d / f"{name}.npz", split_seed=seed, index=np.arange(n), kind=kind,
                      repair_after_episode=repair_flags(sc), episode_minutes=episode_minutes())
            write_csv(d / f"{name}.csv", sc, seed)
        print(f"scenarios {sysname()}/{name}: {time.time() - t0:.1f}s", flush=True)


def save_chunk(folder, d):
    tmp = folder.with_name(folder.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    for k, v in d.items():
        np.save(tmp / f"{k}.npy", v.numpy() if torch.is_tensor(v) else np.asarray(v))
    tmp.rename(folder)


def trajectories(w, env, splits, device):
    base = TRAJ_ROOT / sysname()
    for name in splits:
        t0 = time.time()
        if name == "train":
            ti = train_info()
            for c in range((ti["episodes"] + CHUNK - 1) // CHUNK):
                f = base / "train" / f"chunk_{c:03d}"
                if f.exists():
                    continue                                       # resumable
                n = min(CHUNK, ti["episodes"] - c * CHUNK)
                sc = S.generate(w, n, ti["seed0"] + c, kind="train")
                g = torch.Generator().manual_seed(ti["seed0"] + c)
                pol = MixedBehaviour(env, g, MIX_TRAIN)
                d = collect(env, pol, sc)
                d["kind"] = pol.kind.cpu()
                d["demand_mult"] = sc["demand_mult"].cpu()
                d["scenario_index"] = torch.arange(c * CHUNK, c * CHUNK + n)
                save_chunk(f, d)
                print(f"trajectories {sysname()}/train chunk {c}: {time.time() - t0:.0f}s", flush=True)
        else:
            n, seed, kind, gseed = EVAL_SPLITS[name]
            f = base / name / "chunk_000"
            if f.exists():
                print(f"{f} exists, skipped"); continue
            sc = S.load_npz(ROOT / "data" / "scenarios" / sysname() / f"{name}.npz")
            g = torch.Generator().manual_seed(gseed)
            pol = MixedBehaviour(env, g, MIX_EVAL)
            d = collect(env, pol, sc)
            d["kind"] = pol.kind.cpu()
            d["demand_mult"] = sc["demand_mult"].cpu()
            d["scenario_index"] = torch.arange(n)
            save_chunk(f, d)
            print(f"trajectories {sysname()}/{name}: {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ieee33_siouxfalls", choices=["ieee33_siouxfalls", "ieee69_ema"])
    ap.add_argument("--what", default="all", choices=["scenarios", "trajectories", "all"])
    ap.add_argument("--splits", nargs="+", default=["val", "test", "shift", "train"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="trajectory root (default data/trajectories)")
    a = ap.parse_args()
    global TRAJ_ROOT
    TRAJ_ROOT = Path(a.out) if a.out else ROOT / "data" / "trajectories"
    cfg = base_config()
    if a.what in ("scenarios", "all"):
        scenarios(World(cfg, "cpu"), a.splits)
    if a.what in ("trajectories", "all"):
        w = World(cfg, a.device)
        trajectories(w, VecEnv(w), a.splits, a.device)
    (ROOT / "data" / "generation_meta.json").write_text(json.dumps(
        dict(eval_splits=EVAL_SPLITS, train=TRAIN, chunk=CHUNK, mix_train=MIX_TRAIN, mix_eval=MIX_EVAL,
             note="scenario files: data/scenarios/<system>/<split>.npz; trajectories: data/trajectories/<system>/<split>/chunk_XXX"), indent=1))


if __name__ == "__main__":
    main()
