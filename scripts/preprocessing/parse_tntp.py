"""Parse TNTP network files (Sioux Falls, Eastern Massachusetts) into JSON.

Usage:
  python scripts/parse_tntp.py --net data/raw/tntp/SiouxFalls/SiouxFalls_net.tntp \
      --trips data/raw/tntp/SiouxFalls/SiouxFalls_trips.tntp \
      --node data/raw/tntp/SiouxFalls/SiouxFalls_node.tntp \
      --flow data/raw/tntp/SiouxFalls/SiouxFalls_flow.tntp \
      --out data/processed/siouxfalls.json --name SiouxFalls

Output JSON fields: nodes (id 0-indexed, x, y), links (init_node, term_node 0-indexed,
capacity, length, free_flow_time, b, power), base_flow (from flow file if given,
else Frank-Wolfe UE), fw_flow (always computed for cross-check), congested_time at
demand multiplier 1.0 (BPR: t = t0 * (1 + b (v/c)^power)), and summary stats.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def read_net(path):
    meta, links = {}, []
    lines = Path(path).read_text().splitlines()
    in_data = False
    for ln in lines:
        m = re.match(r"\s*<(.+?)>\s*(.*)", ln)
        if m and not in_data:
            if m.group(1) == "END OF METADATA":
                in_data = True
            else:
                meta[m.group(1)] = m.group(2).strip()
            continue
        if not in_data:
            continue
        s = ln.strip()
        if not s or s.startswith("~"):
            continue
        parts = s.rstrip(";").split()
        if len(parts) < 7:
            continue
        links.append(dict(init_node=int(parts[0]) - 1, term_node=int(parts[1]) - 1,
                          capacity=float(parts[2]), length=float(parts[3]),
                          free_flow_time=float(parts[4]), b=float(parts[5]),
                          power=float(parts[6])))
    return meta, links


def read_trips(path, n_zones):
    text = Path(path).read_text()
    body = text.split("<END OF METADATA>", 1)[1]
    od = np.zeros((n_zones, n_zones))
    for block in re.split(r"Origin", body)[1:]:
        head, _, rest = block.partition("\n")
        o = int(head.strip()) - 1
        for d, v in re.findall(r"(\d+)\s*:\s*([0-9.eE+-]+)", rest):
            od[o, int(d) - 1] += float(v)
    return od


def read_nodes(path):
    nodes = []
    for ln in Path(path).read_text().splitlines()[1:]:
        p = ln.replace(";", " ").split()
        if len(p) >= 3:
            nodes.append(dict(id=int(p[0]) - 1, x=float(p[1]), y=float(p[2])))
    return nodes


def read_flow(path, links):
    idx = {(l["init_node"], l["term_node"]): i for i, l in enumerate(links)}
    flow = np.full(len(links), np.nan)
    for ln in Path(path).read_text().splitlines()[1:]:
        p = ln.split()
        if len(p) >= 3:
            flow[idx[(int(p[0]) - 1, int(p[1]) - 1)]] = float(p[2])
    assert not np.isnan(flow).any(), "flow file missing links"
    return flow


def bpr(t0, cap, b, pw, v):
    return t0 * (1.0 + b * (v / cap) ** pw)


def bpr_integral(t0, cap, b, pw, v):
    return t0 * (v + b * cap / (pw + 1) * (v / cap) ** (pw + 1))


def aon(n_nodes, a, h, cost, od, first_thru):
    """All-or-nothing assignment on shortest paths (dijkstra, per origin)."""
    # Zones below first_thru cannot be traversed; TNTP files here use first_thru=1.
    G = csr_matrix((cost, (a, h)), shape=(n_nodes, n_nodes))
    lid = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(a, h))}
    flow = np.zeros(len(a))
    origins = np.nonzero(od.sum(1) > 0)[0]
    _, pred = dijkstra(G, directed=True, indices=origins, return_predecessors=True)
    for r, o in enumerate(origins):
        for d in np.nonzero(od[o] > 0)[0]:
            if d == o:
                continue
            q = od[o, d]
            j = d
            while j != o:
                i = pred[r, j]
                if i < 0:
                    raise RuntimeError(f"no path {o}->{d}")
                flow[lid[(i, j)]] += q
                j = i
    return flow


def frank_wolfe(links, n_nodes, od, max_iter=500, tol=1e-4, first_thru=1):
    a = np.array([l["init_node"] for l in links])
    h = np.array([l["term_node"] for l in links])
    t0 = np.array([l["free_flow_time"] for l in links])
    cap = np.array([l["capacity"] for l in links])
    b = np.array([l["b"] for l in links])
    pw = np.array([l["power"] for l in links])
    # tiny epsilon keeps zero free-flow links valid edges in the sparse graph
    eps = 1e-9
    x = aon(n_nodes, a, h, t0 + eps, od, first_thru)
    gap = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        t = bpr(t0, cap, b, pw, x)
        y = aon(n_nodes, a, h, t + eps, od, first_thru)
        tstt = float(t @ x)
        sptt = float(t @ y)
        gap = (tstt - sptt) / tstt
        if gap < tol:
            break
        d = y - x
        lo, hi = 0.0, 1.0  # bisection on derivative of Beckmann objective
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            g = bpr(t0, cap, b, pw, x + mid * d) @ d
            if g > 0:
                hi = mid
            else:
                lo = mid
        x = x + 0.5 * (lo + hi) * d
    return x, float(gap), it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--trips")
    ap.add_argument("--node")
    ap.add_argument("--flow")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--fw-iter", type=int, default=500)
    ap.add_argument("--fw-tol", type=float, default=1e-4)
    args = ap.parse_args()

    meta, links = read_net(args.net)
    n_nodes = int(meta["NUMBER OF NODES"])
    n_zones = int(meta["NUMBER OF ZONES"])
    assert len(links) == int(meta["NUMBER OF LINKS"])
    nodes = read_nodes(args.node) if args.node else [dict(id=i, x=None, y=None) for i in range(n_nodes)]
    out = dict(name=args.name, source="https://github.com/bstabler/TransportationNetworks",
               n_nodes=n_nodes, n_zones=n_zones, n_links=len(links),
               first_thru_node=int(meta.get("FIRST THRU NODE", 1)),
               nodes=nodes, links=links, index_base=0)
    t0 = np.array([l["free_flow_time"] for l in links])
    cap = np.array([l["capacity"] for l in links])
    b = np.array([l["b"] for l in links])
    pw = np.array([l["power"] for l in links])

    fw = None
    if args.trips:
        od = read_trips(args.trips, n_zones)
        if n_zones < n_nodes:
            od = np.pad(od, ((0, n_nodes - n_zones), (0, n_nodes - n_zones)))
        out["total_od_demand"] = float(od.sum())
        out["od_matrix"] = od.tolist()
        fw, gap, it = frank_wolfe(links, n_nodes, od, args.fw_iter, args.fw_tol)
        out["fw_flow"] = fw.tolist()
        out["fw_relative_gap"] = gap
        out["fw_iterations"] = it
    if args.flow:
        base = read_flow(args.flow, links)
        out["base_flow_source"] = "tntp_flow_file"
    else:
        assert fw is not None, "need --flow or --trips"
        base = fw
        out["base_flow_source"] = "frank_wolfe_ue_bpr"
    out["base_flow"] = base.tolist()
    ct = bpr(t0, cap, b, pw, base)
    out["congested_time_mult1"] = ct.tolist()
    out["bpr"] = "t = free_flow_time * (1 + b * (flow/capacity)^power)"
    out["stats"] = dict(
        total_link_flow=float(base.sum()),
        tstt=float(ct @ base),
        mean_vc=float(np.mean(base / cap)),
        max_vc=float(np.max(base / cap)),
        mean_congested_over_free=float(np.mean(ct / np.where(t0 > 0, t0, 1))),
    )
    if fw is not None and args.flow:
        out["stats"]["fw_vs_flowfile_rel_l1"] = float(np.abs(fw - base).sum() / base.sum())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(name=args.name, n_nodes=n_nodes, n_links=len(links),
                          fw_gap=out.get("fw_relative_gap"), fw_iter=out.get("fw_iterations"),
                          **out["stats"]), indent=1))


if __name__ == "__main__":
    main()
