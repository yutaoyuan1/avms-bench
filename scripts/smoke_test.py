"""Smoke test: greedy rule and stale-telemetry MILP on the first 5 System 1 test scenarios (12 AVs, default setting).
Per-scenario wENS must equal tests/smoke_reference.json within 1e-6 kWh.

  python scripts/smoke_test.py                         # CPU (what CI runs)
  python scripts/smoke_test.py --write-reference       # regenerate tests/smoke_reference.json, always on CPU
  python scripts/smoke_test.py --device cuda           # greedy on GPU, compared with the published GPU values

The reference file is generated on CPU because CI has no GPU.  The paper numbers (results/reference/) were produced
with the greedy rule on GPU: torch.argsort breaks ties between vehicles at the same node differently on CPU and
CUDA, so greedy wENS differs in some scenarios (System 1 test: 435.367 kWh on CPU vs 436.120 kWh on GPU).  The
MILP baselines always run on CPU and are device independent.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "tests" / "smoke_reference.json"
N = 5


def run(method, device, td):
    cmd = [sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--method", method, "--system", "ieee33_siouxfalls",
           "--split", "test", "--n", str(N), "--workers", "2", "--device", device, "--out", td, "--exp_id", method]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return np.load(Path(td) / "raw" / f"{method}.npz")["wens"].astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--write-reference", action="store_true")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        if a.write_reference:
            pub = {m: np.load(ROOT / "results" / "reference" / "ieee33_siouxfalls" / f"{m}_test_s0.npz")["wens"][:N].tolist()
                   for m in ("greedy", "milp_stale")}
            ref = {"_note": f"System 1, test split, scenarios 0-{N-1}, 12 AVs, setting default. 'cpu' = generated on CPU by "
                            "scripts/smoke_test.py --write-reference (used by CI). 'published_gpu' = first entries of "
                            "results/reference/ieee33_siouxfalls/<method>_test_s0.npz (greedy run on GPU).",
                   "cpu": {m: run(m, "cpu", td).tolist() for m in ("greedy", "milp_stale")},
                   "published_gpu": pub}
            REF.write_text(json.dumps(ref, indent=1) + "\n")
            print("wrote", REF)
            return
        ref = json.loads(REF.read_text())
        ok = True
        for m in ("greedy", "milp_stale"):
            dev = a.device if m == "greedy" else "cpu"
            got = run(m, dev, td)
            exp = np.array(ref["cpu"][m] if dev == "cpu" else ref["published_gpu"][m], dtype=np.float64)
            d = np.abs(got - exp)
            good = bool((d <= a.tol).all())
            ok &= good
            print(f"{m:10s} ({dev}): {'PASS' if good else 'FAIL'}  max |diff| = {d.max():.3g}  wENS = {np.round(got, 3).tolist()}")
    print("SMOKE TEST PASSED" if ok else "SMOKE TEST FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
