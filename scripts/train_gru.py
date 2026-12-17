"""Train the GRU hidden-state filter (supervised, logged trajectories).  Hyperparameters of the shipped checkpoints:
  python scripts/train_gru.py --system ieee33_siouxfalls --seed 0 --steps 20000 --batch 128 --cfg '{"lr": 0.001}' \
      --run_dir runs/gru_s0
Learning-curve subsets: --subset <file.npy> with global episode indices of the training split (chunk order, then
row).  The number of gradient updates does not depend on the subset size.  The final checkpoint is the last step
(no selection on validation data; the validation loss is only logged).
"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from _setup import setup, system_arg

ROOT = setup(system_arg())

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(4)

from avmsbench.config import system_info  # noqa: E402
from avmsbench.data import EpisodeData, load_chunk, prepare  # noqa: E402
from avmsbench.gru_filter import GRUConfig, GRUNet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ieee33_siouxfalls", choices=["ieee33_siouxfalls", "ieee69_ema"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--data", nargs="*", default=None, help="trajectory folders (default data/trajectories/<system>/train)")
    ap.add_argument("--subset", default=None, help=".npy file with the episode indices to train on")
    ap.add_argument("--cfg", default='{"lr": 0.001}')
    ap.add_argument("--run_dir", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"
    sysn = system_info()["name"]
    run = Path(a.run_dir) if Path(a.run_dir).is_absolute() else ROOT / a.run_dir
    run.mkdir(parents=True, exist_ok=True)
    logf = run / "train_log.jsonl"
    from avmsbench.evaluate import model_dims
    c = GRUConfig(**{**model_dims(), **json.loads(a.cfg)})
    net = GRUNet(c).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=c.lr)
    step = 0
    ck = run / "ckpt.pt"
    if ck.exists():
        s = torch.load(ck, weights_only=False); net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); step = s["step"]
    dirs = a.data or [ROOT / "data" / "trajectories" / sysn / "train"]
    idx = np.load(a.subset) if a.subset else None
    data = EpisodeData([Path(d) if Path(d).is_absolute() else ROOT / d for d in dirs], seed=a.seed + 7, indices=idx)
    vd = load_chunk(ROOT / "data" / "trajectories" / sysn / "val" / "chunk_000")
    vb = prepare({k: v.to(dev) for k, v in vd.items() if k not in ("demand_mult", "scenario_index")})
    t0 = time.time(); acc = {}
    meta = dict(system=sysn, seed=a.seed, steps=a.steps, batch=a.batch, cfg=asdict(c), n_episodes=data.n,
                subset=a.subset)
    (run / "args.json").write_text(json.dumps(meta, indent=1))
    while step < a.steps:
        b = data.sample(a.batch, dev)
        loss, info = net.loss(b)
        if not torch.isfinite(loss):
            print("NaN", info); sys.exit(3)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0); opt.step()
        step += 1
        for k, v in info.items():
            acc[k] = acc.get(k, 0) + v
        if step % 500 == 0 or step == a.steps:
            with torch.no_grad():
                net.eval(); _, vi = net.loss(vb); net.train()
            rec = {k: v / 500 for k, v in acc.items()}; acc = {}
            rec.update({"val_" + k: v for k, v in vi.items()}, step=step, elapsed=time.time() - t0)
            with open(logf, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": asdict(c)}, ck)
    torch.save({"net": net.state_dict(), "cfg": asdict(c), "step": step}, run / "gru_final.pt")
    (run / "final.json").write_text(json.dumps(dict(rec, wall_s=time.time() - t0), indent=2))


if __name__ == "__main__":
    main()
