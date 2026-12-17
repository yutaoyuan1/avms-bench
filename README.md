# AVMS-Bench: Autonomous EV Fleets as Mobile Storage under Lossy Telemetry

<!-- badges: fill after Zenodo, delete if unused -->
[![Dataset DOI](https://zenodo.org/badge/DOI/{{DATA_DOI}}.svg)](https://doi.org/{{DATA_DOI}})
[![Code license: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data license: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA.md)

AVMS-Bench is a dataset and benchmark for dispatching a fleet of autonomous electric vehicles (AVs) as mobile
energy storage for critical loads during distribution-grid outages. The dispatcher sees the grid, the road network and
its own fleet only through lossy and delayed telemetry, while dark traffic signals and operational-design-domain (ODD)
limits slow the vehicles down. The release contains the simulator, fixed scenario splits on two coupled systems,
logged trajectories with hidden-state labels, trained baseline checkpoints and per-scenario reference results.

| System | Feeder | Road network | Fleet |
|---|---|---|---|
| System 1 | IEEE 33-bus | Sioux Falls (24 nodes, 76 links) | 6, 12 or 24 AVs (80 kWh, 40 kW) |
| System 2 | IEEE 69-bus | Eastern Massachusetts (74 nodes, 258 links) | 12 AVs |

Decision step 5 min, 24 steps (120 min). Repair times follow a lognormal fit to 1.71 million county-level EAGLE-I outage events (15 min to 24 h).

## Contents

| Component | Location | Size |
|---|---|---|
| Simulator, baselines, Gymnasium-style wrapper (package `avmsbench`) | `src/avmsbench/` | 0.3 MB |
| Scripts: data generation, evaluation, training, reproduction, network download | `scripts/` | 0.1 MB |
| Feeder data and EAGLE-I fit | `data/processed/` | 0.1 MB |
| Scenario files, all splits, both systems | `data/scenarios/` | 180 MB |
| Checkpoints: GRU filter and recurrent MAPPO (5 seeds System 1, 3 seeds System 2) | `checkpoints/` | 90 MB |
| Per-scenario reference results and registry rows | `results/reference/` | 3 MB |
| Logged trajectories with labels, System 1 (release archive) | `data/trajectories/ieee33_siouxfalls/` | 12 GB unpacked, 1.39 GB archive |
| Logged trajectories with labels, System 2 (release archive) | `data/trajectories/ieee69_ema/` | 12 GB unpacked, 1.35 GB archive |
| Road networks (not distributed, created by `scripts/fetch_networks.py`) | `data/processed/siouxfalls.json`, `ema.json` | 0.04 MB |

The trajectory archives are attached to the GitHub release and archived on Zenodo ({{DATA_DOI}}); everything else is
in git. Checksums are in `SHA256SUMS`. The TNTP road networks are not part of the release (see THIRD_PARTY.md).

## Quickstart

```bash
conda env create -f environment.yml && conda activate avmsbench
pip install -e .
python scripts/fetch_networks.py             # downloads the TNTP road networks (pinned commit) and checks SHA-256
python scripts/download_assets.py            # trajectory archives (only needed for Task 1 and training)
python scripts/evaluate.py --method milp_stale --system ieee33_siouxfalls --split test --n 5   # about one minute
python scripts/reproduce_tables.py           # recomputes the reference tables from the shipped per-scenario results
python scripts/smoke_test.py                 # CPU check against tests/smoke_reference.json (what CI runs)
```

## Tasks

**Task 1, offline hidden-state estimation.** From the observation history, predict at every step the outage status of
each bus, the closure of each link inside the ODD (ODD links are known and excluded), the remaining outage minutes of each critical facility and the
background-demand multiplier. Metrics: AUROC and average precision, MAE. Logged trajectories with labels are provided
for train, validation, test and shifted splits. The remaining repair time is capped at the minutes left in the episode.

**Task 2, closed-loop dispatch.** Minimise the weighted energy not served (wENS) of the critical loads over the
episode. Report wENS on the 500 test scenarios with bootstrap 95% intervals, the mean of the worst 10% of scenarios,
the time to first supply and the area under the restoration curve, and wENS on the 200 shifted scenarios.

**Protocol.** Tune on the validation split only. Run each final variant once on test. Report seeds for learned methods.

## Reference results (Task 2, System 1, 12 AVs)

| Method | Test wENS (kWh) | Shifted wENS (kWh) |
|---|---|---|
| Greedy rule | 436.1 [410.1, 462.9] | 431.0 [391.3, 472.1] |
| MILP, stale telemetry | 361.0 [337.1, 385.5] | 393.9 [353.7, 434.5] |
| GRU filter + MILP (5 seeds) | 351.4 [328.1, 375.3] | 384.2 [346.4, 424.5] |
| GRU filter + EV-MILP (5 seeds) | 341.7 [318.6, 365.5] | 377.9 [340.2, 417.1] |
| Recurrent MAPPO (5 seeds) | 380.3 [356.3, 404.9] | 392.6 [358.5, 430.8] |
| MILP, full information (bound, not deployable) | 265.8 [245.0, 287.3] | 274.7 [243.4, 309.7] |

Results reported elsewhere on this benchmark (not part of this code release):

| Method | Test wENS (kWh) | Shifted wENS (kWh) | Source |
|---|---|---|---|
| Physics-grounded world-model planner | 308.1 | 331.0 | T. Yu et al., "World Model Planning for Autonomous Mobile Energy Storage in Distribution Network Restoration," [arXiv:2612.25117](https://arxiv.org/abs/2612.25117), 2026 |

Task 1 reference results (System 1, test, 500 episodes; mean and standard deviation over seeds; scripts/task1_baselines.py):

| Estimator | seeds | Bus AUROC | Bus AP | Link AUROC | Link AP | Repair MAE (min) | mu MAE |
|---|---|---|---|---|---|---|---|
| Last report | 1 | 0.928 | 0.858 | 0.883 | 0.808 | 18.3 | -- |
| Prior | 1 | 0.737 | 0.535 | 0.500 | 0.179 | 20.5 | 0.126 |
| BPR inversion | 1 | -- | -- | -- | -- | -- | 0.010 |
| GRU filter | 5 | 0.991 (0.000) | 0.974 (0.001) | 0.987 (0.000) | 0.961 (0.001) | 19.4 (0.1) | -- |
| GRU filter, 10% data | 3 | 0.984 (0.000) | 0.948 (0.001) | 0.979 (0.001) | 0.940 (0.002) | 26.6 (0.6) | -- |
| GRU filter, 25% data | 3 | 0.988 (0.000) | 0.963 (0.001) | 0.978 (0.001) | 0.937 (0.003) | 23.7 (0.4) | -- |
| GRU filter, 50% data | 3 | 0.990 (0.000) | 0.971 (0.001) | 0.982 (0.000) | 0.946 (0.001) | 20.8 (0.2) | -- |

Last report scores a bus or link that was never reported as 0. The GRU repair-time prediction is clipped to the
minutes left in the episode, like the target.

## Data format

See [DATA_FORMAT.md](DATA_FORMAT.md) for every file, array, unit and index convention, and
[DATASHEET.md](DATASHEET.md) for the datasheet.

## Reproducing the paper numbers

All numbers of the reference table come from `results/reference/` and are recomputed by
`python scripts/reproduce_tables.py` (Table I: System 1, Table II: System 2, information-value decomposition), with the
same bootstrap as the paper (numpy `default_rng(0)`, resampling scenarios after averaging over seeds).

To re-run a baseline from scratch, use `scripts/evaluate.py` with the method, system, split and seed, for example
`python scripts/evaluate.py --method gru_milp_ev --seed 0 --system ieee33_siouxfalls --split test`.
The paper numbers were produced on a GPU (NVIDIA RTX 4080 SUPER) for the greedy rule and MAPPO (exception: greedy and
no dispatch on the System 2 test split were run on CPU, see the `note` field of their registry rows), and on CPU for every
MILP method (stale, full information, GRU + MILP, GRU + EV-MILP; the default of `evaluate.py`). In a clean install of the pinned
environment on this hardware, re-runs give the published per-scenario values exactly (MAPPO on GPU: one of 500
scenarios differs by 3e-5 kWh). Running the greedy rule or MAPPO on
CPU changes some scenarios, because PyTorch breaks ties and sums floats differently on CPU and GPU: greedy
435.37 kWh on CPU versus 436.12 kWh on GPU (System 1 test), MAPPO seed 0 384.23 versus 387.20 kWh. The smoke test and
CI therefore use reference values generated on CPU (`tests/smoke_reference.json`).

Checkpoints are re-trained with `scripts/train_gru.py` (20000 updates, batch 128, learning rate 1e-3, about 3 minutes
on one GPU) and `scripts/train_mappo.py` (220000 episodes, about 10 minutes). Data are regenerated with
`scripts/generate_data.py`; regenerated scenario files are bit-identical to the shipped ones, regenerated trajectories
differ only in `reward`, by at most 8e-6, because of GPU floating-point nondeterminism.

## Citation

```bibtex
{{BIBTEX_DATASET_PAPER}}
```

Please also cite the CEEPE 2027 paper if you use the baseline results: T. Yu et al., "Autonomous EV Fleets as Mobile Storage under Lossy Telemetry: A Coupled Power and Road Testbed and Baseline Study," submitted to CEEPE 2027

## License

Code: MIT ([LICENSE](LICENSE)). Data files and release archives: CC BY 4.0 ([LICENSE-DATA.md](LICENSE-DATA.md)).
The TNTP road networks are not included and not covered by CC BY 4.0; they are downloaded by
`scripts/fetch_networks.py` and used under the TNTP terms (academic research only). Third-party sources are listed in
[THIRD_PARTY.md](THIRD_PARTY.md).

## Contact

Open a GitHub issue, or write to yu.t.1805@m.isct.ac.jp.
