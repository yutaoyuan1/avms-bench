"""Download the TNTP road networks (Sioux Falls, Eastern Massachusetts) from a fixed commit of
github.com/bstabler/TransportationNetworks, check their sha256, and convert them locally into the files the
simulator reads (data/processed/siouxfalls.json, data/processed/ema.json).

  python scripts/fetch_networks.py            # download (skip files already present and correct) + convert + check
  python scripts/fetch_networks.py --check    # only check the converted files

The network files are NOT part of this repository and are not covered by its CC BY 4.0 data licence: they are used
under the terms of the TNTP repository ("Data sets are for academic research purposes only"), see THIRD_PARTY.md.
Raw files go to data/raw/tntp/ and converted files to data/processed/; both are git-ignored.

Checks: every raw file must match its sha256 exactly.  The converted json must match either its exact sha256 or,
if the last bits of the Eastern Massachusetts user-equilibrium flows differ on another CPU / BLAS, the sha256 of the
same json with every float rounded to 6 significant digits.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "d1639b4ef218c17928ba573e806ddf8ba5e7ae6d"   # bstabler/TransportationNetworks master, 2025-06-19
BASE = f"https://raw.githubusercontent.com/bstabler/TransportationNetworks/{COMMIT}/"
RAW = {  # local name -> (upstream path, sha256)
    "SiouxFalls/SiouxFalls_net.tntp": ("SiouxFalls/SiouxFalls_net.tntp", "ace99b24cec69c273ff0cf3d6d074110177f0cc0ae24b0c7a9f4f4cb5e27635c"),
    "SiouxFalls/SiouxFalls_trips.tntp": ("SiouxFalls/SiouxFalls_trips.tntp", "56f9566857f3f66730fd5c4232258d7ee3ac2931a476526331afd062f4958de7"),
    "SiouxFalls/SiouxFalls_node.tntp": ("SiouxFalls/SiouxFalls_node.tntp", "91c0b954dcfc6f6f08f48de1ce9d245261f5188a33aef76acf3ce1fff0809969"),
    "SiouxFalls/SiouxFalls_flow.tntp": ("SiouxFalls/SiouxFalls_flow.tntp", "5d0b83a22ecc3ce79dabb2b2972162b78c5eda571dcb5b3687429d8397654fee"),
    "EMA/EMA_net.tntp": ("Eastern-Massachusetts/EMA_net.tntp", "c806a95307029e8f1a4415e5ac24bff392a3fb720e17ac56b960f0c2028c28ae"),
    "EMA/EMA_trips.tntp": ("Eastern-Massachusetts/EMA_trips.tntp", "004570cf4d191ca1cec21aae0ee304720083617475d6cef91856c3ee483037dd"),
}
R = "data/raw/tntp/"
CONVERT = {  # output -> (parse_tntp.py arguments, exact sha256, sha256 with floats rounded to 6 significant digits)
    "data/processed/siouxfalls.json": (
        ["--net", R + "SiouxFalls/SiouxFalls_net.tntp", "--trips", R + "SiouxFalls/SiouxFalls_trips.tntp",
         "--node", R + "SiouxFalls/SiouxFalls_node.tntp", "--flow", R + "SiouxFalls/SiouxFalls_flow.tntp",
         "--name", "SiouxFalls"],
        "ee33604a8db3e83ba0bc88068371726c8460e5e118456bd8a6b6355173f9bf80", "952cc4b458a15f9cb8152e7e95dd6c8e7e4f68894d685633c03e249b80d480ca"),
    "data/processed/ema.json": (
        ["--net", R + "EMA/EMA_net.tntp", "--trips", R + "EMA/EMA_trips.tntp", "--name", "EasternMassachusetts"],
        "3818142644844807707ab17a7d7c9e1a7778ee9445f8785e296233227324a6e3", "e5efbfcc8008a2e8f4ca1620001a1026ae0d411ea1a7d31597666387a74711fd"),
}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rounded_sha256(p):
    def r(x):
        if isinstance(x, float):
            return float(f"{x:.6g}")
        if isinstance(x, list):
            return [r(v) for v in x]
        if isinstance(x, dict):
            return {k: r(v) for k, v in x.items()}
        return x
    return hashlib.sha256(json.dumps(r(json.loads(Path(p).read_text())), sort_keys=True).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    ok = True
    if not a.check:
        for local, (up, want) in RAW.items():
            f = ROOT / R / local
            if f.exists() and sha256(f) == want:
                continue
            f.parent.mkdir(parents=True, exist_ok=True)
            print("download", BASE + up, flush=True)
            urllib.request.urlretrieve(BASE + up, f)
            if sha256(f) != want:
                print(f"FAIL sha256 {local}"); ok = False
        if not ok:
            sys.exit("raw TNTP files do not match the pinned commit")
        for out, (args, _, _) in CONVERT.items():
            (ROOT / out).parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, str(ROOT / "scripts" / "preprocessing" / "parse_tntp.py"), *args, "--out", out],
                           cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    for out, (_, exact, rnd) in CONVERT.items():
        f = ROOT / out
        if not f.exists():
            print(f"FAIL missing {out}"); ok = False
        elif sha256(f) == exact:
            print(f"OK   {out} (exact sha256)")
        elif rounded_sha256(f) == rnd:
            print(f"OK   {out} (equal after rounding floats to 6 significant digits)")
        else:
            print(f"FAIL {out} differs from the reference conversion"); ok = False
    print("NETWORKS OK" if ok else "NETWORKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
