"""Parse MATPOWER case69.m (Baran & Wu 1989 69-bus feeder) into JSON.

The .m file is read as text only (never executed). In MATPOWER v2 of case69,
bus Pd/Qd are in kW/kvar and branch r/x in ohm (converted later in the .m file).

Usage:
  python scripts/parse_ieee69.py --m data/raw/ieee69/case69.m --out data/processed/ieee69.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np


def block(text, name):
    m = re.search(r"mpc\.%s\s*=\s*\[(.*?)\];" % re.escape(name), text, re.S)
    rows = []
    for ln in m.group(1).splitlines():
        ln = ln.split("%")[0].strip().rstrip(";").strip()
        if ln:
            rows.append([float(v) for v in ln.split()])
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", default="data/raw/ieee69/case69.m")
    ap.add_argument("--out", default="data/processed/ieee69.json")
    args = ap.parse_args()
    text = Path(args.m).read_text()
    assert "specified in kW & kVAr here" in text and "specified in ohms here" in text, \
        "unexpected units in case69.m"
    bus = block(text, "bus")
    br = block(text, "branch")
    base_kv = float(bus[0, 9])
    buses = [dict(id=int(b[0]) - 1, name=int(b[0]), type=int(b[1]), p_kw=float(b[2]),
                  q_kvar=float(b[3]), vmax=float(b[11]), vmin=float(b[12])) for b in bus]
    lines = [dict(from_bus=int(l[0]) - 1, to_bus=int(l[1]) - 1, r_ohm=float(l[2]),
                  x_ohm=float(l[3]), status=int(l[10])) for l in br]
    ptot, qtot = bus[:, 2].sum(), bus[:, 3].sum()
    # radiality check: n-1 branches, connected
    n = len(buses)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for l in lines:
        parent[find(l["from_bus"])] = find(l["to_bus"])
    connected = len({find(i) for i in range(n)}) == 1
    out = dict(name="IEEE 69-bus (Baran & Wu 1989)",
               source="https://github.com/MATPOWER/matpower/blob/master/data/case69.m",
               citation="M. E. Baran and F. F. Wu, IEEE Trans. Power Delivery 4(1):725-734, 1989",
               base_kv=base_kv, base_mva=10.0, slack_bus=0, index_base=0,
               buses=buses, lines=lines,
               tie_lines_note="case69.m contains only the 68 radial branches; no tie switches.",
               stats=dict(n_buses=n, n_lines=len(lines), radial=bool(len(lines) == n - 1 and connected),
                          total_p_kw=float(ptot), total_q_kvar=float(qtot)))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["stats"]))


if __name__ == "__main__":
    main()
