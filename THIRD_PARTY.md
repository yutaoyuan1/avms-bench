# Third-party data and software

## Road networks (Sioux Falls, Eastern Massachusetts): not distributed

Source: Transportation Networks for Research Core Team, "Transportation Networks for Research",
https://github.com/bstabler/TransportationNetworks (commit d1639b4ef218c17928ba573e806ddf8ba5e7ae6d).
Sioux Falls network: L. J. LeBlanc, E. K. Morlok and W. P. Pierskalla, Transportation Research 9(5), 309-318, 1975.

**This repository and its release archives contain no TNTP file, raw or processed.** The network files are used under
the terms of the TNTP repository, which states: "All data is currently donated. Data sets are for academic research
purposes only. Users are fully responsible for any results or conclusions obtained by using these data sets."
(see also https://github.com/bstabler/TransportationNetworks/issues/45). **They are not covered by the CC BY 4.0 data
license of this release.**

`python scripts/fetch_networks.py` downloads these files from the pinned commit into `data/raw/tntp/`, checks their
SHA-256, and converts them locally (`scripts/preprocessing/parse_tntp.py`) into `data/processed/siouxfalls.json` and
`data/processed/ema.json`, whose SHA-256 it checks as well (both folders are git-ignored):

| Upstream file | SHA-256 |
|---|---|
| SiouxFalls/SiouxFalls_net.tntp | ace99b24cec69c273ff0cf3d6d074110177f0cc0ae24b0c7a9f4f4cb5e27635c |
| SiouxFalls/SiouxFalls_trips.tntp | 56f9566857f3f66730fd5c4232258d7ee3ac2931a476526331afd062f4958de7 |
| SiouxFalls/SiouxFalls_node.tntp | 91c0b954dcfc6f6f08f48de1ce9d245261f5188a33aef76acf3ce1fff0809969 |
| SiouxFalls/SiouxFalls_flow.tntp | 5d0b83a22ecc3ce79dabb2b2972162b78c5eda571dcb5b3687429d8397654fee |
| Eastern-Massachusetts/EMA_net.tntp | c806a95307029e8f1a4415e5ac24bff392a3fb720e17ac56b960f0c2028c28ae |
| Eastern-Massachusetts/EMA_trips.tntp | 004570cf4d191ca1cec21aae0ee304720083617475d6cef91856c3ee483037dd |

Changes made by the local conversion: node ids from 0; links keep the file order with capacity, length, free-flow time
and the BPR parameters (b = 0.15, power = 4); node coordinates for Sioux Falls (Eastern Massachusetts has none, the
simulator computes a spectral layout); base link flows from the TNTP flow file for Sioux Falls and from a Frank-Wolfe
user equilibrium (BPR, 500 iterations) for Eastern Massachusetts, which has no flow file.

The scenarios, trajectories, checkpoints and reference results generated with these networks are our own data and are
licensed under CC BY 4.0 (LICENSE-DATA.md). They contain link indices and simulated travel-time observations, not the
network files themselves.

## Outage-duration calibration (EAGLE-I)

Data: C. Brelsford, S. Tennille, A. Myers, S. Chinthavali, V. Tansakul, M. Denman et al., "The Environment for
Analysis of Geo-Located Energy Information's Recorded Electricity Outages 2014-2025", figshare,
https://doi.org/10.6084/m9.figshare.24237376 (CC BY 4.0; the 2014-2022 files were used). Earlier version:
V. Tansakul et al., "EAGLE-I Power Outage Data 2014-2022", Oak Ridge National Laboratory,
https://doi.org/10.13139/ORNLNCCS/1975202 .
Descriptor: C. Brelsford, S. Tennille, A. Myers, S. Chinthavali, V. Tansakul, M. Denman et al., "A dataset of
recorded electricity outages by United States county 2014-2022", Scientific Data 11, 271, 2024,
https://doi.org/10.1038/s41597-024-03095-5 .

This release does not redistribute EAGLE-I records. It contains only `data/processed/eaglei_fit.json`: the fitted
lognormal parameters of county-level outage durations (events of at least 100 customers out, 15 min to 24 h:
n = 1,713,215, mu = 4.380, sigma = 1.090, mean 144.7 min; plus a sensitivity fit) and log-binned duration histograms.

## Distribution feeders

IEEE 33-bus feeder: M. E. Baran and F. F. Wu, IEEE Trans. Power Delivery 4(2), 1401-1407, 1989.
IEEE 69-bus feeder: M. E. Baran and F. F. Wu, IEEE Trans. Power Delivery 4(1), 725-734, 1989.
`data/processed/case33.json` was exported from pandapower's `case33bw` (pandapower 3.5.6, BSD 3-Clause license).
`data/processed/ieee69.json` was converted from MATPOWER `data/case69.m` (MATPOWER, https://matpower.org; the MATPOWER
license states that case files are included with permission or converted from public sources) with
`scripts/preprocessing/parse_ieee69.py`. Both files hold bus loads and branch impedances of these published test
feeders.

## Software

Python dependencies are listed with exact versions in `environment.yml` and `requirements.txt`.
The MILP baselines use HiGHS through SciPy 1.17.1 (`scipy.optimize.milp`). MILP results can change with the solver
version.
