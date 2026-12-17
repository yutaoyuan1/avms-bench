"""Recompute the reference tables of the CEEPE paper from the shipped per-scenario results (results/reference/).

  python scripts/reproduce_tables.py            # writes results/tables/*.md and prints them

Table I   System 1 (IEEE 33-bus + Sioux Falls), 12 AVs: wENS on the 500 test and 200 shifted scenarios.
Table II  System 2 (IEEE 69-bus + Eastern Massachusetts), 12 AVs: test and shifted scenarios.
Info      Information-value decomposition (System 1 test, full-information MILP with one group of quantities
          replaced by its stale value).
Statistics (same as the paper): per-scenario wENS averaged over seeds, then a bootstrap over scenarios
(numpy default_rng(0); 10000 resamples for the Table I test column, 2000 for the shifted column and Table II, 1000
for the worst-10% interval of Table II).  No baseline is re-run.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from avmsbench.stats import bootstrap_ci, paired_diff_ci, worst10_ci  # noqa: E402

REF = ROOT / "results" / "reference"
LABEL = {"noop": "No dispatch", "greedy": "Greedy rule", "milp_stale": "MILP, stale telemetry",
         "gru_milp": "GRU filter + MILP", "gru_milp_ev": "GRU filter + EV-MILP", "mappo": "Recurrent MAPPO",
         "milp_full": "MILP, full information (bound, not deployable)"}


def rows(system):
    return [json.loads(l) for l in (REF / system / "registry.jsonl").read_text().splitlines() if l.strip()]


def per_scen(rs):
    return np.stack([np.load(ROOT / r["path"])["wens"] for r in sorted(rs, key=lambda r: r["seed"])], 0).mean(0)


def sel(R, method, split):
    return [r for r in R if r["method"] == method and r["split"] == split]


def fmt(m, lo, hi):
    return f"{m:.1f} [{lo:.1f}, {hi:.1f}]"


def md(title, header, body):
    out = [f"**{title}**", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(x) for x in r) + " |" for r in body]) + "\n"


def table1():
    R = rows("ieee33_siouxfalls")
    body = []
    for m in ["greedy", "milp_stale", "gru_milp", "gru_milp_ev", "mappo", "milp_full"]:
        t, s = sel(R, m, "test"), sel(R, m, "shift")
        lab = LABEL[m] + (f" ({len(t)} seeds)" if len(t) > 1 else "")
        body.append([lab, fmt(*bootstrap_ci(per_scen(t))), fmt(*bootstrap_ci(per_scen(s), n_boot=2000))])
    return md("Table I. System 1, 12 AVs: wENS (kWh) [95% CI]", ["Method", "Test wENS (kWh)", "Shifted wENS (kWh)"], body)


def table2():
    R = rows("ieee69_ema")
    body = []
    for m in ["noop", "greedy", "milp_full", "milp_stale", "gru_milp", "gru_milp_ev", "mappo"]:
        for split in ("test", "shift"):
            rs = sel(R, m, split)
            x = per_scen(rs)
            g = per_scen(sel(R, "greedy", split))
            d = fmt(*paired_diff_ci(x, g, n_boot=2000)) if m != "greedy" else ""
            body.append([LABEL[m], split, len(rs), fmt(*bootstrap_ci(x, n_boot=2000)), fmt(*worst10_ci(x, n_boot=1000)), d])
    return md("Table II. System 2, 12 AVs", ["Method", "Split", "Seeds", "wENS [95% CI]", "Worst-10% wENS [95% CI]",
                                              "Diff vs greedy [95% CI]"], body)


def table_info():
    R = [r for r in rows("ieee33_siouxfalls") if r["method"] == "milp_full_swap"]
    v = {r["quantity"]: float(np.load(ROOT / r["path"])["wens"].mean()) for r in R}
    order = ["full", "repair", "load", "demand", "outage", "vehicles"]
    return md("Information-value decomposition, System 1 test (full-information MILP, one group stale)",
              ["Quantity", "wENS"], [[q, f"{v[q]:.1f}"] for q in order if q in v])


def main():
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for name, f in (("table1_system1", table1), ("table2_system2", table2), ("info_value_test", table_info)):
        text = f()
        (out / f"{name}.md").write_text(text)
        print(text)


if __name__ == "__main__":
    main()
