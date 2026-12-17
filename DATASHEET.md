# Datasheet for AVMS-Bench v1.0.0

Following Gebru et al., "Datasheets for Datasets", Communications of the ACM 64(12), 2021.

## Motivation

**For what purpose was the dataset created?** To compare dispatch and state-estimation methods for autonomous EV
fleets that serve critical loads as mobile storage during distribution outages, when telemetry is lost and delayed and
the outage also affects the road network (dark signals, ODD limits). Existing studies used different systems and
assumptions and rarely modelled lossy telemetry over the coupled power, road and fleet system.

**Who created it and on behalf of which entity?** Taoyuan Yu, Kui Wang, Jian Zhong, Zongdian Li, Tao Yu, Institute of Science Tokyo.

**Who funded the creation?** None

## Composition

**What do the instances represent?** One instance is an outage scenario on a coupled feeder and road network, with
its hidden parameters (failed lines, repair times, closed links, demand and load multipliers, telemetry loss and
delay) and, for logged splits, one trajectory of observations, actions, rewards and hidden-state labels.

**How many instances are there?** System 1: 200000 training episodes, 200 validation, 500 test and 200 shifted scenarios. System 2: 100000 training episodes, 200 validation, 500 test and 200 shifted scenarios. Every scenario has one logged trajectory (train: the training episodes themselves).

**Is it a sample of a larger set?** The scenarios are drawn from the generator in this repository with fixed seeds.
Any number of further scenarios can be generated with the same code.

**What data does each instance consist of?** See DATA_FORMAT.md.

**Is there a label or target?** Yes. Hidden-state labels for Task 1, and the closed-loop objective (wENS) for Task 2.

**Is any information missing?** Observations are missing by design (packet loss, delay, 70% of links unprobed).
The training scenario file leaves out the in-episode random streams (packet-drop, probe and stall draws, about 14 GB); they are regenerated exactly from the chunk seed. The original System 2 training trajectories were deleted during the research project and regenerated with the same code and seeds (see DATA_FORMAT.md).

**Are there recommended splits?** Yes: train, validation (200 scenarios), test (500 scenarios) and shifted (200
scenarios with contiguous road damage and packet-drop rates of 0.7 to 0.8) on System 1, and the same four splits with the same sizes and seeds on System 2.

**Are there errors, noise or redundancies?** The data are simulated. Known modelling simplifications are listed under
"Limitations" below.

**Is the dataset self-contained?** No, in one respect: the TNTP road networks (Sioux Falls, Eastern Massachusetts) are
not redistributed. `scripts/fetch_networks.py` downloads them from a pinned commit and checks their SHA-256
(THIRD_PARTY.md). Everything else is in the repository and the release archives.

**Does it contain confidential data, data about people, or offensive content?** No. EAGLE-I enters only through
county-level outage durations that were fitted to a lognormal distribution. No individual or utility data are included.

## Collection process

**How was the data acquired?** By simulation. Feeder voltages follow LinDistFlow, validated against AC power flow
(pandapower) with a mean absolute voltage error of 0.48e-3 p.u. over 29,629 bus samples. Link travel times follow the
BPR function with TNTP parameters. Repair times are drawn from a lognormal fit to EAGLE-I outage durations.

**Over what timeframe?** The release was generated in December 2026. EAGLE-I calibration data cover 2014 to 2022.

**Were ethical review processes conducted?** Not applicable, no human subjects.

## Preprocessing, cleaning, labelling

Labels are computed by the simulator at every step: bus outage, link unusable (closed or outside the ODD), remaining facility outage (capped at 120 min, divided by 120) and the demand multiplier. Repair times in the scenario files are the raw draws, flagged when they exceed the episode. The Task 1 evaluation masks the substation, ODD links and energised facilities. The hidden scenario parameters (including raw repair draws and every random stream) are saved alongside the derived
labels, so other label definitions can be computed by re-simulating an episode from its scenario and logged actions.

## Uses

**Tasks already used for.** The CEEPE 2027 baseline study T. Yu et al., "Autonomous EV Fleets as Mobile Storage under Lossy Telemetry: A Coupled Power and Road Testbed and Baseline Study," submitted to CEEPE 2027, the world-model study
T. Yu et al., "World Model Planning for Autonomous Mobile Energy Storage in Distribution Network Restoration," [arXiv:2612.25117](https://arxiv.org/abs/2612.25117), 2026 and the dataset paper {{DATASET_PAPER_CITATION}}.

**What should it not be used for?** Results do not transfer directly to real feeders or fleets. The dark-signal
travel-time factor, the stall probability, the ODD share and the telemetry model are modelling assumptions, not
measurements. Use the shifted split and the sensitivity settings to check how conclusions depend on them.

## Distribution

**How is it distributed?** GitHub (https://github.com/yutaoyuan1/avms-bench) for code and small files, GitHub release assets and Zenodo
({{DATA_DOI}}) for archives. **License:** code MIT, data CC BY 4.0.

## Maintenance

**Who maintains it?** Taoyuan Yu (yu.t.1805@m.isct.ac.jp). **How to report errors?** GitHub issues.
**Will it be updated?** Fixes are released as new versions with a CHANGELOG entry. Test scenarios of v1 stay frozen.
Results must state the dataset version.

## Limitations

- Simulation only. LinDistFlow and BPR models, no AC dynamics, no microscopic traffic simulation.
- The telemetry model draws packet loss independently per message; the delay is fixed per scenario.
- Learned baselines were trained with simulator labels, which in practice would come from post-event records.
- The dark-signal factor (x2), stall probability (0.2, 5 min), ODD share (20%) and telemetry ranges are design settings, not measurements.
- Repair times come from county-level outage durations, not feeder-level repair records.
- The greedy rule and MAPPO give slightly different results on CPU and GPU (tie-breaking and float summation in PyTorch); the paper numbers are GPU numbers for these two methods (except greedy on the System 2 test split, run on CPU; see the registry notes).
- Regenerated trajectories differ from the shipped ones in `reward` by up to 8e-6 (GPU floating-point nondeterminism).
