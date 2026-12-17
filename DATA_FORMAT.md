# Data format, AVMS-Bench v1.0.0

Every field listed here exists in the files, and every field in the files is listed here. Units are SI or stated
explicitly. Buses are numbered from 0 (substation = 0).

## Conventions

- Decision step 5 min, 24 steps per episode (120 min), inner physical step 1 min. Observations and labels are stored
  for t = 0..24 (25 snapshots, the state before each decision and after the last one); actions, rewards and energy
  for the 24 decision steps.
- Bus, link, facility and vehicle indices:
  - Buses `0..n_bus-1` (33 on System 1, 69 on System 2), substation = bus 0. Line `m` (1..n_bus-1) is the branch that
    feeds bus `m` in the radial feeder; index 0 of every line array is unused (never faulted, repair 1e9).
  - Road links `0..n_link-1` are the directed links of the TNTP network file in file order (76 Sioux Falls, 258 Eastern
    Massachusetts); road nodes `0..n_node-1` are the TNTP node ids minus 1.
  - Critical facilities `0, 1, 2` sit at buses (17, 32, 24) on System 1 and (26, 64, 45) on System 2, with weights
    3, 2, 1 and critical demand 160, 120, 80 kW.
  - Access points (where vehicles can connect) `0..4` sit at buses (16, 13, 31, 29, 23) on System 1 and
    (24, 60, 43, 14, 33) on System 2, each mapped to the nearest road node.
  - Vehicle slots `0..23`; slot `v` holds a vehicle when `v < n_veh` (`present`). Absent slots are zero in observations
    and their actions are ignored.
- Missing values in observations: a quantity that was never received is 0 and its `ever` flag is 0; after a first
  report the last received value is kept, with its age in steps (clamped at 8) and a `fresh` flag (received this step).
  Telemetry is delivered with the scenario delay (0 to 3 steps) and dropped with the scenario drop rate; each step only
  30% of the links report a speed (probe vehicles).
- Random seeds: scenario k of split s is the k-th draw of `numpy.random.default_rng(seed_s)` with seed_s = 1001 (val),
  2002 (test), 3003 (shift). Training episodes come in chunks of 8192: chunk c is drawn from
  `default_rng(10000000 + c)` on System 1 and `default_rng(70000000 + c)` on System 2.

## Directory layout

```
data/
  generation_meta.json                 split sizes, seeds, chunk size, behaviour mixes
  processed/case33.json                IEEE 33-bus feeder (from pandapower case33bw)
  processed/ieee69.json                IEEE 69-bus feeder (from MATPOWER case69)
  processed/eaglei_fit.json            lognormal fit of EAGLE-I outage durations (parameters and histograms only)
  processed/siouxfalls.json            created locally by scripts/fetch_networks.py (not distributed)
  processed/ema.json                   created locally by scripts/fetch_networks.py (not distributed)
  scenarios/<system>/{train,val,test,shift}.npz   hidden scenario parameters
  scenarios/<system>/{train,val,test,shift}.csv   scalar fields of the same scenarios
  trajectories/<system>/<split>/chunk_XXX/<key>.npy   logged episodes (release archives)
checkpoints/<system>/gru_s<seed>.pt, mappo_s<seed>.pt
results/reference/<system>/<method>_<split>_s<seed>.npz, registry.jsonl, provenance.csv
```

`<system>` is `ieee33_siouxfalls` (System 1) or `ieee69_ema` (System 2).

## Splits

| Split | System | Scenarios | Seeds | Purpose |
|---|---|---|---|---|
| train | System 1 | 200000 (25 chunks) | 10000000 + chunk | training (logged trajectories) |
| val | System 1 | 200 | 1001 | tuning and model selection |
| test | System 1 | 500 | 2002 | final evaluation, run once |
| shift | System 1 | 200 | 3003 | distribution shift: spatially clustered closures (15-30% of links), drop rate 0.7-0.8 |
| train | System 2 | 100000 (13 chunks) | 70000000 + chunk | training |
| val | System 2 | 200 | 1001 | tuning |
| test | System 2 | 500 | 2002 | final evaluation |
| shift | System 2 | 200 | 3003 | distribution shift (as System 1) |

## Scenario files

`data/scenarios/<system>/<split>.npz`. n = scenarios in the split, V = 24 vehicle slots, n_bus, n_link as above,
T = 24.

| Key | Shape | Dtype | Unit | Description |
|---|---|---|---|---|
| n_veh | [n] | int64 | vehicles | fleet size drawn for the scenario (6 to 24); evaluation overrides it (12 AVs in the reference tables) |
| veh_node0 | [n, V] | int64 | road node | initial node of each vehicle slot |
| soc0 | [n, V] | float32 | fraction | initial state of charge, uniform 0.4 to 1.0 (80 kWh battery) |
| line_fault | [n, n_bus] | bool | | faulted lines (1 to 3, at least one critical facility de-energised) |
| repair | [n, n_bus] | float32 | min after t = 0 | raw lognormal repair draw (mean 144.7 min, sigma of log 1.090, EAGLE-I fit), never truncated; 1e9 for lines without a fault. A line is repaired at the first physical minute >= repair |
| repair_after_episode | [n, n_bus] | bool | | faulted line whose raw repair draw exceeds the episode (`repair > episode_minutes`); it is never repaired within the episode |
| episode_minutes | [] | int64 | min | episode length, 120 |
| link_closed | [n, n_link] | bool | | links closed by damage (both directions of a road) |
| odd_closed | [n, n_link] | bool | | links outside the operational design domain (20% of the open roads), known to the dispatcher |
| demand_mult | [n] | float32 | | background travel-demand multiplier mu (BPR congestion), uniform 0.3 to 0.8 |
| load_factor | [n] | float32 | | multiplier of the non-critical feeder loads |
| crit_mult | [n, 3] | float32 | | multiplier of each facility's critical demand (lambda_f) |
| drop_p | [n] | float32 | | telemetry packet-drop probability (0.1 to 0.6; 0.7 to 0.8 on shift) |
| delay | [n] | int64 | decision steps | telemetry delay, 0 to 3 |
| u_drop | [n, T+1, V+n_bus+n_link] | float32 | | uniform draws for packet drops (vehicles, buses, links); a report arrives if u >= drop_p |
| u_probe | [n, T+1, n_link] | float32 | | uniform draws for link-speed probes; a link reports if u < 0.3 |
| u_stall | [n, 120, V] | float32 | | uniform draws for stalls at dark intersections (probability 0.2, 5 min), per minute and vehicle |
| split_seed | [] | int64 | | seed of the split (val, test, shift files) |
| index | [n] | int64 | | scenario index within the split (val, test, shift files) |
| kind | [] | str | | `train` (standard generator) or `shift` (val, test, shift files) |
| chunk | [n] | int64 | | training chunk of each episode (train file only) |
| chunk_seed | [n] | int64 | | seed of that chunk (train file only) |
| row | [n] | int64 | | row of the episode within its chunk (train file only) |

`train.npz` leaves out `u_drop`, `u_probe` and `u_stall` because of their size (about 14 GB uncompressed); they are regenerated
exactly from the chunk seed by `scripts/generate_data.py`. The `.csv` files hold one row per scenario with `index`,
`split_seed` (and `chunk`, `row` for train), `n_veh`, `demand_mult`, `load_factor`, `drop_p`, `delay`,
`crit_mult_0..2`, `n_line_fault`, `n_link_closed`, `n_odd_closed`, `repair_min_mean_raw` (mean raw repair draw over the
faulted lines, min) and `n_repair_after_episode`.

**Truncation of repair times.** The scenario files store the raw draws. About 35% of the faulted lines have a draw
above 120 min (`repair_after_episode`). Two derived quantities are capped, and the raw draws remain available:
the trajectory label `fac_rem` is capped at 120 min (the training target of the GRU filter), and the Task 1 target
"remaining repair time" is capped at the minutes left in the episode (120 - 5t), because nothing after the episode can
be observed or scored. Statistics of repair times (stats in the dataset paper) use the raw draws.

## Trajectory files

`data/trajectories/<system>/<split>/chunk_XXX/<key>.npy`, one episode per scenario (val, test, shift: `chunk_000`
holds all scenarios of the split in order; train: chunks of 8192 episodes). B = episodes in the chunk, D = observation
length, K = 3 facilities.

| Key | Shape | Dtype | Unit | Description |
|---|---|---|---|---|
| obs | [B, T+1, D] | float16 | see below | dispatcher observation before each decision and after the last |
| dest | [B, T, V] | uint8 | | destination action per slot (see action encoding) |
| level | [B, T, V] | uint8 | | discharge-level action per slot |
| can_act | [B, T+1, V] | bool | | slot can take a new action (present and not travelling) |
| present | [B, V] | bool | | slot holds a vehicle (`v < n_veh`) |
| n_veh | [B] | int64 | vehicles | fleet size of the episode (the scenario's own fleet size) |
| reward | [B, T] | float32 | kWh-weighted | -(weighted energy not served) - 1.0 x low-SOC vehicles away from the depot - 200 x squared-voltage violation |
| ens | [B, T, K] | float16 | kWh | energy not served at each facility during the step (unweighted) |
| served_kw | [B, T, K] | float16 | kW | mean critical power served at each facility during the step |
| bus_out | [B, T+1, n_bus] | bool | | label: bus de-energised |
| link_blocked | [B, T+1, n_link] | bool | | label: link unusable (closed by damage or outside the ODD) |
| fac_rem | [B, T+1, K] | float16 | fraction of 120 min | label: remaining outage of each facility (max over its faulted upstream lines of repair - minute), divided by 120 and capped at 1 |
| kind | [B] | int64 | | behaviour policy of the episode: 0 random, 1 greedy rule, 2 noisy greedy |
| demand_mult | [B] | float32 | | label: demand multiplier mu of the scenario |
| scenario_index | [B] | int64 | | index of the scenario in the split (train: global episode index, chunk x 8192 + row) |

Behaviour policies used to log the trajectories: per episode one of random actions, the greedy rule
(`baselines/greedy.py`) or a noisy greedy rule (random action per vehicle with probability epsilon, epsilon uniform
0.1 to 0.5 per episode). Mix 0.333 / 0.333 / 0.334 for train (as the research data generator), 1/3 each for val, test
and shift; `torch.Generator` seeded with the chunk seed (train) or 4242 / 4243 / 4244 (val / test / shift).

Provenance of the training trajectories:
- System 1: the arrays are the original files the shipped checkpoints were trained on. Regenerating them with
  `scripts/generate_data.py` reproduces every array exactly except `reward`, where a few dozen entries differ by at
  most 8e-6 (floating-point nondeterminism of the GPU power-flow sums; two regenerations: 87 entries, max 3.8e-6, and
  85 entries, max 7.6e-6). The same holds between two regenerations of any split (System 2 train: 15 entries, System 1
  test: 1 entry).
- System 2: the original files were deleted during the research project to save disk space; the shipped files were
  regenerated with the same code and seeds. Bit equality cannot be checked. The shipped System 2 GRU checkpoints
  reach their training loss on these episodes (1.01 to 1.03) and a clearly higher loss on fresh episodes from an unused
  seed (1.35 to 1.38), so these are the episodes they were trained on.
- val: identical to the research validation logs for both systems. test and shift logs are new (not used in training).

## Observation vector

Length 1134 on System 1 and 2260 on System 2: 24 x 23 vehicle features, n_bus x 6 bus features, n_link x 5 link
features, 4 global features, concatenated in this order (vehicle-major, then feature).

| Slice | Content | Unit |
|---|---|---|
| vehicle v, 0 | present | 0/1 |
| vehicle v, 1 | fresh (report received this step) | 0/1 |
| vehicle v, 2 | age of the last report / 8, clamped at 1 | |
| vehicle v, 3-4 | reported position x, y (road coordinates min-max scaled to [0, 1]; System 2 uses a spectral layout, TNTP has no coordinates) | |
| vehicle v, 5 | reported state of charge | fraction |
| vehicle v, 6 | reported grid-connected | 0/1 |
| vehicle v, 7-11 | reported access point (one-hot, 5) | 0/1 |
| vehicle v, 12 | reported at depot | 0/1 |
| vehicle v, 13 | reported discharge power / 40 kW | |
| vehicle v, 14 | in transit (dispatcher's own knowledge) | 0/1 |
| vehicle v, 15-21 | last commanded destination (one-hot, 7) | 0/1 |
| vehicle v, 22 | current discharge level / 2 | |
| bus b, 0 | fresh | 0/1 |
| bus b, 1 | age / 8, clamped at 1 | |
| bus b, 2 | reported energised | 0/1 |
| bus b, 3 | reported voltage deviation (|V| - 1 pu) x 10, 0 if de-energised | |
| bus b, 4 | reported served critical power / nominal facility demand (160, 120, 80 kW; facility buses only, 0 elsewhere) | |
| bus b, 5 | ever reported | 0/1 |
| link l, 0 | fresh | 0/1 |
| link l, 1 | age / 8, clamped at 1 | |
| link l, 2 | reported speed ratio free-flow time / travel time (0 = closed) | |
| link l, 3 | ever reported | 0/1 |
| link l, 4 | outside the ODD (known, static) | 0/1 |
| global 0 | t / 24 | |
| global 1 | vehicles present / 24 | |
| global 2 | dispatch allowed (minute >= dispatch delay) | 0/1 |
| global 3 | dispatch delay / 15 min | |

All vehicle features of absent slots are 0.

## Action encoding

Per vehicle slot and decision step two integers: `dest` in 0..6 (0-4 = access point 0-4, 5 = stay where you are,
6 = return to the depot) and `level` in 0..2 (discharge power 0, 20 or 40 kW at unit power factor). A vehicle in
transit keeps its destination (actions of slots with `can_act = 0` are ignored); after arriving at an access point it
needs one decision step (5 min) to connect before it can discharge.

## Hidden-state labels (Task 1 targets)

| Target | Shape | Mask | Description |
|---|---|---|---|
| Bus outage | [T, n_bus] | substation excluded | 1 if the bus is de-energised (`bus_out`) |
| Link closure | [T, n_link] | ODD links excluded | 1 if the link is closed by damage (`link_blocked` on links inside the ODD) |
| Remaining repair time | [T, 3] | facility de-energised | minutes until the facility is re-energised, capped at the minutes left (from `fac_rem` x 120 and `t`) |
| Demand multiplier | [1] | none | background demand multiplier mu (`demand_mult`) |

T here is 24 (steps t = 0..23, the observation before each decision).

## Reference results

`results/reference/<system>/<method>_<split>_s<seed>.npz`, one value per scenario in split order (12 AVs, default
setting). Methods: `noop`, `greedy`, `milp_stale`, `milp_full`, `gru_milp`, `gru_milp_ev`, `mappo`, and on System 1
`milp_full_swap_<quantity>_test_s0.npz` (information-value runs: full-information MILP with one group of quantities
replaced by its stale value). `registry.jsonl` holds the matching registry rows (path rewritten to the release),
`provenance.csv` the source row of every file.

| Key | Shape | Unit | Description |
|---|---|---|---|
| wens | [n] | kWh | weighted energy not served (weights 3, 2, 1) |
| ens | [n] | kWh | energy not served, unweighted, summed over facilities |
| ens_fac | [n, 3] | kWh | energy not served per facility |
| first_supply | [n, 3] | min | minute of the first vehicle supply per facility, NaN if never supplied |
| auc | [n] | fraction | mean served fraction of the critical demand over the 24 steps |
| served_curve | [n, 24] | fraction | served fraction per step |
| n_low | [n] | vehicle-steps | vehicles below 20% state of charge away from the depot |
| viol | [n] | pu^2 | summed squared-voltage limit violation (0.90 to 1.05 pu) |
| ret | [n] | | episode return (sum of rewards) |
| latency_s_per_scen_step | [24] | s | decision time per step, averaged over scenarios |
| solve_s | [n x 24] | s | MILP solve time per decision; only in the files of the MILP methods (milp_*, gru_milp*) |

## Checksums

`SHA256SUMS` lists every file in `data/` (except the locally created road networks), `checkpoints/` and
`results/reference/`. Check with `sha256sum -c SHA256SUMS` after unpacking the release archives.
`SHA256SUMS_repo` lists the subset that is in git (used by CI). `scripts/fetch_networks.py` checks the road networks.
