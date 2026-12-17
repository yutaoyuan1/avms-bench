"""Fit a lognormal distribution to county-level outage event durations from EAGLE-I.

Data: EAGLE-I recorded electricity outages 2014-2022 (ORNL, figshare doi
10.6084/m9.figshare.24237376, CC BY 4.0). Each row = (fips_code, county, state,
customers_out, run_start_time) at 15-minute resolution; only intervals with
customers_out > 0 are recorded.

Event definition (per county): a maximal run of consecutive 15-min records
(timestamp gap exactly 15 min) with customers_out >= threshold. Duration =
number of records * 15 min. Missing intervals end an event (conservative).

Threshold (primary): customers_out >= 100 (absolute). Sensitivity variant: also
customers_out >= max(100, 1% of modeled county customers from MCC.csv), if MCC is
available.

Usage:
  python scripts/fit_eaglei.py --raw data/raw/eaglei --years 2014-2022 \
      --out data/processed/eaglei_fit.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

T0 = np.datetime64("2014-01-01T00:00:00")


def load_year(path, min_abs, chunksize=5_000_000):
    """Stream one year; keep (fips, t15, customers_out) rows with customers_out >= min_abs."""
    parts = []
    for ch in pd.read_csv(path, usecols=["fips_code", "customers_out", "run_start_time"],
                          dtype={"fips_code": "string", "customers_out": "float64"},
                          chunksize=chunksize):
        ch = ch[ch["customers_out"] >= min_abs]
        if ch.empty:
            continue
        fips = pd.to_numeric(ch["fips_code"], errors="coerce")
        t = pd.to_datetime(ch["run_start_time"], errors="coerce")
        ok = fips.notna() & t.notna()
        t15 = ((t[ok].values.astype("datetime64[s]") - T0).astype(np.int64) // 900).astype(np.int32)
        parts.append(pd.DataFrame({"fips": fips[ok].astype(np.int32).values, "t": t15,
                                   "c": ch["customers_out"][ok].astype(np.float32).values}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["fips", "t", "c"])


def events_from(df):
    """Return durations (minutes) and peak customers of contiguous runs per county."""
    df = df.drop_duplicates(["fips", "t"]).sort_values(["fips", "t"], kind="mergesort")
    f = df["fips"].values
    t = df["t"].values.astype(np.int64)
    c = df["c"].values
    new = np.ones(len(df), dtype=bool)
    new[1:] = (f[1:] != f[:-1]) | (t[1:] - t[:-1] != 1)
    eid = np.cumsum(new) - 1
    n = np.bincount(eid)
    peak = np.zeros(len(n), dtype=np.float32)
    np.maximum.at(peak, eid, c)
    return n * 15.0, peak


def fit_lognormal(d):
    s, loc, scale = stats.lognorm.fit(d, floc=0)
    mu, sigma = float(np.log(scale)), float(s)
    return dict(mu=mu, sigma=sigma, median_min=float(np.exp(mu)),
                mean_min=float(np.exp(mu + sigma ** 2 / 2)),
                empirical_median_min=float(np.median(d)), empirical_mean_min=float(np.mean(d)),
                empirical_p90_min=float(np.percentile(d, 90)), n_events=int(len(d)))


def summarize(dur, label, threshold_desc):
    bins = np.unique(np.round(np.logspace(np.log10(15), np.log10(max(dur.max(), 16) + 15), 41) / 15) * 15)
    counts, edges = np.histogram(dur, bins=bins)
    win = dur[(dur >= 15) & (dur <= 1440)]
    return dict(label=label, threshold=threshold_desc,
                fit_all=fit_lognormal(dur),
                fit_15min_24h=fit_lognormal(win),
                share_le_24h=float(np.mean(dur <= 1440)),
                hist=dict(bin_edges_min=edges.tolist(), counts=counts.tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/eaglei")
    ap.add_argument("--years", default="2014-2022")
    ap.add_argument("--min-abs", type=float, default=100.0)
    ap.add_argument("--out", default="data/processed/eaglei_fit.json")
    args = ap.parse_args()
    y0, y1 = (int(x) for x in args.years.split("-"))
    raw = Path(args.raw)
    frames, used = [], []
    for y in range(y0, y1 + 1):
        p = raw / f"eaglei_outages_{y}.csv"
        if not p.exists():
            print(f"skip {y}: missing")
            continue
        t1 = time.time()
        df = load_year(p, args.min_abs)
        frames.append(df)
        used.append(y)
        print(f"{y}: kept {len(df):,} rows in {time.time() - t1:.0f}s", flush=True)
    df = pd.concat(frames, ignore_index=True)
    del frames

    out = dict(source="EAGLE-I (ORNL), figshare doi:10.6084/m9.figshare.24237376, CC BY 4.0",
               years_used=used,
               event_definition="per county, maximal run of consecutive 15-min records "
                                "(gap exactly 15 min) with customers_out >= threshold; "
                                "duration = records * 15 min",
               fit_method="scipy.stats.lognorm.fit(floc=0) MLE; mu=log(scale), sigma=shape")
    dur, peak = events_from(df)
    prim = summarize(dur, "primary", f"customers_out >= {args.min_abs:g}")
    out.update(threshold=prim["threshold"], primary=prim)
    # convenient top-level numbers (15 min - 24 h window, used by scenario generator)
    f = prim["fit_15min_24h"]
    out.update(mu=f["mu"], sigma=f["sigma"], median_min=f["median_min"], mean_min=f["mean_min"],
               n_events=f["n_events"], n_events_all=prim["fit_all"]["n_events"])

    mcc = raw / "MCC.csv"
    if mcc.exists():
        m = pd.read_csv(mcc, encoding="utf-8-sig")
        cols = {c.lower(): c for c in m.columns}
        fc = cols.get("county_fips") or [c for c in m.columns if "fips" in c.lower()][0]
        cc = cols.get("customers") or [c for c in m.columns if "customer" in c.lower()][0]
        cust = pd.Series(m[cc].values, index=pd.to_numeric(m[fc], errors="coerce").astype("Int64"))
        cust = cust[~cust.index.isna()]
        cust = cust.groupby(level=0).sum()
        thr = np.maximum(args.min_abs, 0.01 * df["fips"].map(cust).fillna(0).values)
        df2 = df[df["c"].values >= thr]
        d2, _ = events_from(df2)
        out["sensitivity_1pct_customers"] = summarize(
            d2, "sensitivity", f"customers_out >= max({args.min_abs:g}, 1% of MCC county customers)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    show = {k: out[k] for k in ["years_used", "threshold", "mu", "sigma", "median_min", "mean_min",
                                 "n_events", "n_events_all"]}
    show["fit_all"] = prim["fit_all"]
    if "sensitivity_1pct_customers" in out:
        show["sens_15min_24h"] = out["sensitivity_1pct_customers"]["fit_15min_24h"]
    print(json.dumps(show, indent=1))


if __name__ == "__main__":
    main()
