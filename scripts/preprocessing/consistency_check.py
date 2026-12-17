"""T03: LinDistFlow vs pandapower AC power flow on random environment states (greedy rollouts).
For each sampled state the exact nodal net loads used by the env (energised loads minus vehicle injections,
islanded served critical loads minus islanded vehicle draw) are passed to pandapower.  The substation is the
slack for the energised component; every supplied island gets a 1.0 pu reference (grid-forming) at its root."""
import argparse, json, sys, warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import pandapower as pp
import pandapower.networks as pn

from avmsbench import scenarios as S
from avmsbench.baselines.greedy import Greedy
from avmsbench.config import EnvConfig, base_config
from avmsbench.env import VecEnv
from avmsbench.world import World


def collect(n, seed, load_hi=None):
    cfg = base_config()
    if load_hi:
        cfg.load_factor_hi = load_hi
    w = World(cfg, "cpu")
    env = VecEnv(w)
    rng = np.random.default_rng(seed)
    sc = S.generate(w, n, seed, cfg=cfg)
    env.reset(sc)
    pol = Greedy(env)
    stop_at = torch.as_tensor(rng.integers(1, cfg.T + 1, size=n))
    rec = {k: None for k in ["u", "root", "p", "q", "fault", "lf"]}
    out = {k: [] for k in rec}
    U = torch.zeros(n, w.gd.n_bus); RT = torch.zeros(n, w.gd.n_bus, dtype=torch.long)
    Pn = torch.zeros(n, w.gd.n_bus); Qn = torch.zeros(n, w.gd.n_bus); FL = torch.zeros(n, w.gd.n_bus, dtype=torch.bool)
    for t in range(cfg.T):
        d, l = pol.act()
        env.step(d, l)
        sel = stop_at == t + 1
        U[sel] = env.u[sel]; RT[sel] = env.last_root[sel]; Pn[sel] = env.last_p_net[sel]; Qn[sel] = env.last_q_net[sel]
        FL[sel] = env.last_fault[sel]
    return w, U.numpy(), RT.numpy(), Pn.numpy(), Qn.numpy(), FL.numpy(), sc["load_factor"].numpy()


def ac_voltages(root, p_kw, q_kvar, fault):
    net = pn.case33bw()
    net.load.drop(net.load.index, inplace=True)
    net.ext_grid.drop(net.ext_grid.index, inplace=True)
    for li in net.line.index:
        tb = int(net.line.at[li, "to_bus"])
        if not net.line.at[li, "in_service"]:
            continue
        if fault[tb]:
            net.line.at[li, "in_service"] = False
    for b in range(len(p_kw)):
        if abs(p_kw[b]) > 1e-9 or abs(q_kvar[b]) > 1e-9:
            pp.create_load(net, b, p_mw=p_kw[b] / 1000, q_mvar=q_kvar[b] / 1000)
    comps = np.unique(root)
    active = np.zeros(len(root), dtype=bool)
    for r in comps:
        members = root == r
        if r == 0 or np.abs(p_kw[members]).sum() > 1e-6:
            pp.create_ext_grid(net, int(r), vm_pu=1.0)
            active |= members
    pp.runpp(net, algorithm="nr", max_iteration=50, numba=True)
    vm = net.res_bus.vm_pu.values
    return vm, active


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--load_hi", type=float, default=None)
    ap.add_argument("--out", default="results/consistency.json")
    ap.add_argument("--fig", default="figures/consistency.png")
    a = ap.parse_args()
    w, U, RT, Pn, Qn, FL, LF = collect(a.n, a.seed, a.load_hi)
    v_lin_all, v_ac_all, heavy_all, minv = [], [], [], []
    fails = 0
    for i in range(a.n):
        try:
            vm, act = ac_voltages(RT[i], Pn[i], Qn[i], FL[i])
        except Exception:
            fails += 1
            continue
        vl = np.sqrt(np.clip(U[i], 0, None))
        m = act & np.isfinite(vm)
        v_lin_all.append(vl[m]); v_ac_all.append(vm[m])
        # heavily loaded buses: energised buses whose AC voltage is in the lowest decile of this state or < 0.95
        heavy_all.append((vm[m] < 0.95))
        minv.append(vm[m].min())
    vl = np.concatenate(v_lin_all); va = np.concatenate(v_ac_all); hv = np.concatenate(heavy_all)
    err = np.abs(vl - va)
    res = dict(n_states=a.n, n_failed=fails, n_bus_samples=int(err.size),
               mean_abs_err_pu=float(err.mean()), max_abs_err_pu=float(err.max()),
               p95_abs_err_pu=float(np.percentile(err, 95)),
               heavy_def="buses with AC voltage < 0.95 pu",
               heavy_n=int(hv.sum()), heavy_mean_abs_err_pu=float(err[hv].mean()) if hv.any() else None,
               heavy_max_abs_err_pu=float(err[hv].max()) if hv.any() else None,
               mean_signed_err_pu=float((vl - va).mean()),
               min_ac_voltage=float(np.min(minv)), load_factor_range=[float(LF.min()), float(LF.max())],
               seed=a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7, 3))
    ax[0].scatter(va, vl, s=2, alpha=0.3, color="#3a6ea5")
    lo = min(va.min(), vl.min()); ax[0].plot([lo, 1.0], [lo, 1.0], color="k", lw=0.8)
    ax[0].set_xlabel("AC voltage (pu, pandapower)"); ax[0].set_ylabel("LinDistFlow voltage (pu)")
    ax[1].hist(err * 1000, bins=50, color="#3a6ea5")
    ax[1].set_xlabel("|error| (1e-3 pu)"); ax[1].set_ylabel("bus samples")
    fig.tight_layout(); Path(a.fig).parent.mkdir(parents=True, exist_ok=True); fig.savefig(a.fig, dpi=200)


if __name__ == "__main__":
    main()
