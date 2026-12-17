# Changelog

All notable changes are listed here. Test and shifted scenarios of a major version never change.

## [1.0.0] - 2026-12-17

First public release.

- Simulator of the coupled feeder, road network and AV fleet with four AV-specific couplings.
- Scenario splits on System 1 (IEEE 33-bus and Sioux Falls) and System 2 (IEEE 69-bus and Eastern Massachusetts).
- Logged trajectories with hidden-state labels for Task 1.
- Baselines: greedy rule, rolling MILP on stale telemetry, GRU filter with MILP, GRU filter with EV-MILP,
  recurrent MAPPO, full-information MILP bound. Checkpoints and per-scenario reference results.
- Task 1 baselines (last report, prior, BPR inversion, GRU filter) and metrics.
- Gymnasium-style single-episode wrapper (`avmsbench.gym_env.AVMSEnv`).
- TNTP road networks are downloaded and converted locally (`scripts/fetch_networks.py`), not redistributed.
