"""Task 1 (offline hidden-state estimation) reference estimators on the logged trajectories.

  python scripts/task1_baselines.py --system ieee33_siouxfalls --splits val test shift \
      --estimators stale prior bpr gru --out results/task1_logs
  python scripts/task1_baselines.py --system ieee33_siouxfalls --estimators gru --name gru_f0.10 \
      --ckpts runs/gru_f0.10_s{seed}/gru_final.pt --seeds 0 1 2 --out results/task1_logs

Writes <out>/<estimator>__s<seed>__<system>__<split>.npz with the arrays of the Task 1 metric script, for the
T = 24 decision steps t = 0..23 (the observation at step t is the one the dispatcher sees before deciding at t):
  bus_true/bus_score/bus_mask [N,T,B]   bus de-energised; mask excludes the substation bus 0
  link_true/link_score/link_mask [N,T,E]  link closed; mask excludes ODD-closed links (known to the dispatcher)
  rep_true/rep_pred/rep_mask [N,T,F]   remaining outage minutes of facility f, capped at the minutes left (120 - 5 t);
                                        mask: facility de-energised at t
  mu_true [N], mu_pred [N,T]           background demand multiplier
Estimators
  stale  last received report: bus alarm (1 if the last report says de-energised, 0 if never reported), link closure
         report (1 if the last speed report is 0); repair: outage persists to the end of the episode. No mu.
  prior  base rates of the training split per bus / link and step, mean remaining minutes per facility and step over
         training steps where the facility is de-energised, training mean of mu.
  bpr    mu from the model-free BPR inversion of the reported speeds (utils_standalone.dm_evidence). Only mu.
  gru    GRU filter checkpoint(s): sigmoid of the bus / link logits, repair head x 120 min clipped at the minutes
         left. No mu.
"""
import argparse
import json
from pathlib import Path

from _setup import setup, system_arg

ROOT = setup(system_arg())

import numpy as np  # noqa: E402
import torch  # noqa: E402

from avmsbench.config import base_config, system_info  # noqa: E402
from avmsbench.data import chunk_files, load_chunk  # noqa: E402
from avmsbench.env import BUS_F, LINK_F, VEH_F  # noqa: E402
from avmsbench.world import World  # noqa: E402

T = 24
DT = 5


def sysname():
    return system_info()["name"]


def load_split(split):
    d = load_chunk(ROOT / "data" / "trajectories" / sysname() / split / "chunk_000")
    with np.load(ROOT / "data" / "scenarios" / sysname() / f"{split}.npz") as z:
        odd = z["odd_closed"]
    return {k: v.numpy() for k, v in d.items()}, odd


def labels(d, odd, fac_bus):
    N = d["obs"].shape[0]
    bus = d["bus_out"][:, :T].astype(np.float32)
    bmask = np.ones_like(bus, dtype=bool); bmask[..., 0] = False
    link = d["link_blocked"][:, :T].astype(np.float32)
    lmask = np.broadcast_to(~odd[:, None, :], link.shape).copy()
    left = (120 - DT * np.arange(T, dtype=np.float32))[None, :, None]
    rep = np.minimum(d["fac_rem"][:, :T].astype(np.float32) * 120.0, left)
    rmask = d["bus_out"][:, :T][..., list(fac_bus)].astype(bool)
    return dict(bus_true=bus, bus_mask=bmask, link_true=link, link_mask=lmask, rep_true=rep, rep_mask=rmask,
                mu_true=d["demand_mult"].astype(np.float32)), N


def obs_parts(obs, V, nb, m):
    i0 = V * VEH_F
    bus = obs[..., i0:i0 + nb * BUS_F].reshape(*obs.shape[:-1], nb, BUS_F)
    link = obs[..., i0 + nb * BUS_F:i0 + nb * BUS_F + m * LINK_F].reshape(*obs.shape[:-1], m, LINK_F)
    return bus, link


def est_stale(d, w):
    obs = d["obs"][:, :T].astype(np.float32)
    bus, link = obs_parts(obs, base_config().max_veh, w.gd.n_bus, w.rd.n_link)
    bus_score = ((bus[..., 5] > 0.5) & (bus[..., 2] < 0.5)).astype(np.float32)   # ever reported and last report out
    link_score = ((link[..., 3] > 0.5) & (link[..., 2] <= 1e-6)).astype(np.float32)  # ever reported and speed 0
    N, F = obs.shape[0], len(base_config().fac_bus)
    left = (120 - DT * np.arange(T, dtype=np.float32))[None, :, None]
    return dict(bus_score=bus_score, link_score=link_score, rep_pred=np.broadcast_to(left, (N, T, F)).copy())


def prior_stats(fac_bus):
    """Base rates from the training split (all chunks, memory-mapped)."""
    tr = ROOT / "data" / "trajectories" / sysname() / "train"
    with np.load(ROOT / "data" / "scenarios" / sysname() / "train.npz") as z:
        odd_all, mu_all = z["odd_closed"], z["demand_mult"]
    sb = sl = nl = None; rs = rn = None; n = 0
    for f in chunk_files([tr]):
        c = load_chunk(f)
        idx = c["scenario_index"].numpy()
        b = c["bus_out"][:, :T].numpy().astype(np.float64)
        lk = c["link_blocked"][:, :T].numpy()
        ok = ~odd_all[idx][:, None, :]
        rem = np.minimum(c["fac_rem"][:, :T].numpy().astype(np.float64) * 120.0, (120 - DT * np.arange(T))[None, :, None])
        msk = c["bus_out"][:, :T].numpy()[..., list(fac_bus)]
        sb = b.sum(0) if sb is None else sb + b.sum(0)
        sl = (lk & ok).sum(0).astype(np.float64) if sl is None else sl + (lk & ok).sum(0)
        nl = np.broadcast_to(ok, lk.shape).sum(0).astype(np.float64) if nl is None else nl + np.broadcast_to(ok, lk.shape).sum(0)
        rs = (rem * msk).sum(0) if rs is None else rs + (rem * msk).sum(0)
        rn = msk.sum(0).astype(np.float64) if rn is None else rn + msk.sum(0)
        n += b.shape[0]
    return dict(bus=sb / n, link=sl / np.maximum(nl, 1), rep=rs / np.maximum(rn, 1), mu=float(mu_all.mean()), n=n)


def est_prior(N, P):
    return dict(bus_score=np.broadcast_to(P["bus"], (N,) + P["bus"].shape).astype(np.float32).copy(),
                link_score=np.broadcast_to(P["link"], (N,) + P["link"].shape).astype(np.float32).copy(),
                rep_pred=np.broadcast_to(P["rep"], (N,) + P["rep"].shape).astype(np.float32).copy(),
                mu_pred=np.full((N, T), P["mu"], dtype=np.float32))


def est_bpr(d, w):
    from avmsbench.utils_standalone import dm_evidence
    obs = torch.from_numpy(d["obs"][:, :T].astype(np.float32))
    road = dict(flow=w.road.flow.cpu(), cap=w.road.cap.cpu(), b=w.road.b.cpu(), pw=w.road.pw.cpu())
    mu = dm_evidence(obs, base_config().max_veh, w.gd.n_bus, road)[..., 0]
    return dict(mu_pred=mu.numpy().astype(np.float32))


@torch.no_grad()
def est_gru(d, ckpt, dev):
    from avmsbench.gru_filter import GRUConfig, GRUNet
    s = torch.load(ckpt, weights_only=False, map_location=dev)
    net = GRUNet(GRUConfig(**s["cfg"])).to(dev); net.load_state_dict(s["net"]); net.eval()
    obs = torch.from_numpy(d["obs"][:, :T].astype(np.float32)).to(dev)
    lk, bs, fc, _ = net(obs)
    left = (120 - DT * np.arange(T, dtype=np.float32))[None, :, None]
    # the repair head is trained on remaining minutes capped at 120; the target is capped at the minutes left in the
    # episode, which every estimator knows, so the prediction is clipped the same way
    return dict(bus_score=torch.sigmoid(bs).cpu().numpy(), link_score=torch.sigmoid(lk).cpu().numpy(),
                rep_pred=np.minimum((torch.sigmoid(fc) * 120.0).cpu().numpy(), left))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ieee33_siouxfalls", choices=["ieee33_siouxfalls", "ieee69_ema"])
    ap.add_argument("--splits", nargs="+", default=["val", "test", "shift"])
    ap.add_argument("--estimators", nargs="+", default=["stale", "prior", "bpr", "gru"])
    ap.add_argument("--name", default=None, help="file name of the estimator (default: estimator id)")
    ap.add_argument("--ckpts", default="checkpoints/{system}/gru_s{seed}.pt", help="GRU checkpoint pattern")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--out", default="results/task1_logs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = base_config()
    w = World(cfg, "cpu")
    P = None
    seeds = a.seeds if a.seeds is not None else ([0, 1, 2, 3, 4] if sysname() == "ieee33_siouxfalls" else [0, 1, 2])
    for split in a.splits:
        d, odd = load_split(split)
        lab, N = labels(d, odd, cfg.fac_bus)
        for e in a.estimators:
            runs = []
            if e == "stale":
                runs = [(0, est_stale(d, w))]
            elif e == "prior":
                if P is None:
                    P = prior_stats(cfg.fac_bus)
                    (out / f"prior_stats__{sysname()}.json").write_text(json.dumps(
                        dict(n_train=P["n"], mu=P["mu"], bus_rate_mean=float(P["bus"].mean()),
                             link_rate_mean=float(P["link"].mean()), rep_mean=P["rep"].mean(0).tolist())))
                runs = [(0, est_prior(N, P))]
            elif e == "bpr":
                runs = [(0, est_bpr(d, w))]
            elif e == "gru":
                for s in seeds:
                    ck = Path(a.ckpts.format(system=sysname(), seed=s))
                    ck = ck if ck.is_absolute() else ROOT / ck
                    runs.append((s, est_gru(d, ck, a.device)))
            else:
                raise ValueError(e)
            for s, pred in runs:
                f = out / f"{a.name or e}__s{s}__{sysname()}__{split}.npz"
                np.savez_compressed(f, **lab, **pred)
                print("wrote", f.name, flush=True)


if __name__ == "__main__":
    main()
