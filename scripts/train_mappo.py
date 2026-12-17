"""T12: train recurrent MAPPO online in the GPU env (mixed fleet 6-24, random slot order per episode).

python scripts/train_mappo.py --system ieee33_siouxfalls --name mappo_s0 --seed 0 --episodes 220000 \
    --cfg '{"lr": 0.00015, "ent": 0.005, "epochs": 8}'   (hyperparameters of the shipped checkpoints)
The shipped checkpoint is runs/<name>/policy.pt (best validation wENS, selected on the validation split only).
Budget: --episodes environment episodes (same total as the world-model pipeline: 200k offline + 20k online).
"""
import argparse, json, sys, time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(4)
import torch.nn.functional as F

from _setup import setup, system_arg

ROOT = setup(system_arg())
from avmsbench import evaluate as E
from avmsbench import scenarios as S
from avmsbench.config import EnvConfig
from avmsbench.env import VEH_F
from avmsbench.mappo import MappoConfig, MappoNet, MappoPolicy, hidden_vec


def permute_obs(obs, perm, V=24):
    B = obs.shape[0]
    vb = obs[:, : V * VEH_F].reshape(B, V, VEH_F).gather(1, perm.unsqueeze(-1).expand(B, V, VEH_F))
    return torch.cat([vb.reshape(B, -1), obs[:, V * VEH_F:]], -1)


def unpermute(x, perm):
    """x [B,V] in permuted order (slot i holds env slot perm[i]) -> env order."""
    out = torch.empty_like(x)
    out.scatter_(1, perm, x)
    return out


@torch.no_grad()
def collect(env, net, sc, gen):
    c = net.c
    B, V, T = sc["n_veh"].shape[0], env.V, env.cfg.T
    obs = env.reset(sc)
    perm = torch.argsort(torch.rand(B, V, device=env.dev, generator=gen), 1)
    pres_p = env.present.gather(1, perm)
    h, hv = net.init_state(B, env.dev)
    buf = {k: [] for k in ["obs", "hid", "mask", "dest", "level", "logp", "val", "rew"]}
    for t in range(T):
        op = permute_obs(obs, perm)
        hid = hidden_vec(env)
        ld, ll, h = net.actor_step(op, h)
        v, hv = net.critic_step(op, hid, pres_p, hv)
        dd = torch.distributions.Categorical(logits=ld); dl = torch.distributions.Categorical(logits=ll)
        d = dd.sample(); l = dl.sample()
        mask_p = env.can_act().gather(1, perm)
        logp = dd.log_prob(d) + dl.log_prob(l)
        obs, r, done, info = env.step(unpermute(d, perm), unpermute(l, perm))
        for k, x in zip(buf, [op, hid, mask_p, d, l, logp, v, r * c.reward_scale]):
            buf[k].append(x)
    out = {k: torch.stack(v, 1) for k, v in buf.items()}      # [B, T, ...]
    out["present"] = pres_p
    m = env.episode_metrics()
    return out, float(m["wens"].mean()), float(sum(buf["rew"]).mean() / c.reward_scale)


def gae(rew, val, gamma, lam):
    B, T = rew.shape
    adv = torch.zeros_like(rew)
    last = torch.zeros(B, device=rew.device)
    for t in reversed(range(T)):
        nv = val[:, t + 1] if t + 1 < T else torch.zeros(B, device=rew.device)
        delta = rew[:, t] + gamma * nv - val[:, t]
        last = delta + gamma * lam * last
        adv[:, t] = last
    return adv, adv + val


def update(net, opt, buf, c: MappoConfig):
    B, T = buf["rew"].shape
    adv, ret = gae(buf["rew"], buf["val"], c.gamma, c.lam)
    adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = {}
    for ep in range(c.epochs):
        order = torch.randperm(B, device=adv.device)
        for i in range(0, B, c.minibatch):
            idx = order[i:i + c.minibatch]
            nb = len(idx)
            h, hv = net.init_state(nb, adv.device)
            pl, vl, el = 0.0, 0.0, 0.0
            cnt = 0.0
            for t in range(T):
                op = buf["obs"][idx, t]
                ld, ll, h = net.actor_step(op, h)
                v, hv = net.critic_step(op, buf["hid"][idx, t], buf["present"][idx], hv)
                dd = torch.distributions.Categorical(logits=ld); dl = torch.distributions.Categorical(logits=ll)
                logp = dd.log_prob(buf["dest"][idx, t]) + dl.log_prob(buf["level"][idx, t])
                ratio = (logp - buf["logp"][idx, t]).exp()
                m = buf["mask"][idx, t].float()
                a = adv_n[idx, t].unsqueeze(1)
                s1 = ratio * a; s2 = ratio.clamp(1 - c.clip, 1 + c.clip) * a
                pl = pl - (torch.min(s1, s2) * m).sum()
                el = el + ((dd.entropy() + dl.entropy()) * m).sum()
                cnt = cnt + m.sum()
                vl = vl + ((v - ret[idx, t]) ** 2).sum()
            cnt = cnt.clamp(min=1)
            loss = pl / cnt - c.ent * el / cnt + c.vf * vl / (nb * T)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            stats = dict(pl=(pl / cnt).item(), vl=(vl / (nb * T)).item(), ent=(el / cnt).item())
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ieee33_siouxfalls", choices=["ieee33_siouxfalls", "ieee69_ema"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=220000)
    ap.add_argument("--val_every", type=int, default=10, help="iterations")
    ap.add_argument("--fleet", type=int, default=None, help="fixed fleet size (E5 single-size control)")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--init", default=None, help="E7: start from this policy checkpoint")
    ap.add_argument("--setting", default="default", help="E7: env setting for training (e.g. e7)")
    ap.add_argument("--seed_base", type=int, default=None)
    ap.add_argument("--no_val", action="store_true", help="E7: no validation-based selection; final weights -> policy.pt")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    run = ROOT / "runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    logf = run / "train_log.jsonl"
    md = E.model_dims()
    c = MappoConfig(**{"obs_dim": md["obs_dim"], "hid_dim": md["n_link"] + md["n_bus"] + 3, **json.loads(a.cfg)})
    net = MappoNet(c).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=c.lr, eps=1e-5)
    it, eps_done, best = 0, 0, (1e9, -1)
    ck = run / "ckpt.pt"
    if ck.exists():
        s = torch.load(ck, weights_only=False)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"])
        it, eps_done, best = s["it"], s["eps"], tuple(s["best"])
        print(f"resumed it={it} eps={eps_done}", flush=True)
    elif a.init:
        net.load_state_dict(torch.load(ROOT / a.init, weights_only=False)["net"])
        print(f"initialised from {a.init}", flush=True)
    (run / "args.json").write_text(json.dumps(dict(vars(a), cfg=asdict(c)), indent=2))
    env, _ = E.make_env(a.setting, dev)
    w = env.w
    val_sc = E.apply_scen_overrides(E.load_split("val"), {}, a.fleet or 12)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    t0 = time.time()
    seed_base = 20_000_000 + 1_000_000 * a.seed + (500_000 if a.fleet else 0)
    if a.seed_base is not None:
        seed_base = a.seed_base + 1_000_000 * a.seed

    def save(path):
        torch.save({"net": net.state_dict(), "cfg": asdict(c), "it": it, "eps": eps_done}, path)

    while eps_done < a.episodes:
        n = min(c.n_env, a.episodes - eps_done)
        sc = S.generate(w, n, seed_base + it, kind="train", fleet=a.fleet)
        buf, wens, ret = collect(env, net, sc, gen)
        st = update(net, opt, buf, c)
        it += 1; eps_done += n
        rec = dict(it=it, eps=eps_done, train_wens=wens, train_ret=ret, elapsed=time.time() - t0, **st)
        if not all(np.isfinite(v) for v in st.values()):
            (run / "nan_dump.json").write_text(json.dumps(rec)); print("NaN", rec, flush=True); sys.exit(3)
        with open(logf, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if it % 5 == 0:
            print(json.dumps(rec), flush=True)
        if a.no_val:
            if eps_done >= a.episodes:
                save(run / "policy.pt")
            continue
        if it % a.val_every == 0 or eps_done >= a.episodes:
            pol = MappoPolicy(env, net, seed=a.seed)
            net.eval()
            res = E.rollout(env, pol, val_sc, batch=200)
            net.train()
            vw = float(res["wens"].mean())
            vr = dict(kind="val", it=it, eps=eps_done, val_wens=vw, val_ret=float(res["ret"].mean()))
            with open(logf, "a") as f:
                f.write(json.dumps(vr) + "\n")
            print("VAL", json.dumps(vr), flush=True)
            if vw < best[0]:
                best = (vw, it); save(run / "policy.pt")
            save(run / "policy_last.pt")
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "it": it, "eps": eps_done, "best": list(best)}, ck)
    (run / "best.json").write_text(json.dumps(dict(best_val_wens=best[0], best_it=best[1], episodes=eps_done)))
    print("done", best, flush=True)


if __name__ == "__main__":
    main()
