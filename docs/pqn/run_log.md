# PQN run log

What was run for the paper, when, where, and at which commit. Every value below is
read from the runs' own `provenance.yaml` and `run_info.jsonl` (or from git), not
from memory. Pilots and levers are in `pilot_log.md`; the pre-set analysis is in
`analysis_plan.md`.

## Environment (all runs)

- Machine: Northeastern Explorer cluster, Slurm `short` partition, CPU only
- Software: Python 3.12, torch 2.14.1, gymnasium 1.4.0, numpy 2.5.5 (`environment.yml`)
- Launch script: `experiments/run_grid.sh` (one Slurm array task per run)
- Every run records its commit, dirty flag, host, and Slurm job in `provenance.yaml`;
  all 165 runs below are clean (`git_dirty: false`)

## Main grid (`results/pqn_main/`)

| | |
|---|---|
| Commit / tag | `575a77c` (`grid-pqn-v1`) |
| Config | `experiments/configs/pqn_main.yaml`; commands in `experiments/commands/pqn_main.txt` |
| Runs | 60 = 3 conditions (standard, augment, equivariant) × 10 seeds × {continual, reinit per task} |
| Slurm jobs | 12174673 (array task 1, test), 12178823 (array tasks 2–60) |
| Started / finished | Thu 11/26 19:46 – Thu 11/26 23:31 (cluster local time) |
| Wall time per run | median 23 min, max 37 min, on 25 compute nodes |
| Status | 60/60 finished, none missing, none rerun |
| Copied to laptop | rsync Fri 11/27; one incomplete copy (4 runs missing config.yaml and run_info.jsonl) was re-copied before analysis. `find_runs` now flags such folders (`dfd2758`). |

## Extra blocks (`results/pqn_blocks/`)

| | |
|---|---|
| Commit / tag | `14a0163` (`blocks-pqn-v1`) |
| Commands | `experiments/commands/pqn_blocks.txt` |
| Runs | 45 = ReDo (5), equivariant + ReDo (5), LayerNorm off: standard and equivariant, continual and reinit (20), matched compute hidden 91, continual and reinit (10), agent reinit reference (5); seeds 0–4 |
| Slurm job | 12191919 |
| Started / finished | Fri 11/27 10:34 – Fri 11/27 11:19 |
| Wall time per run | median 23 min, max 37 min, on 21 compute nodes |
| Status | 45/45 finished, none missing, none rerun |

## Width sweep (`results/pqn_blocks/width_<h>/`)

| | |
|---|---|
| Commit / tag | `f632a0a` (`sweep-pqn-v1`) |
| Plan | `analysis_plan.md`, Width sweep section, committed in the same commit before launch |
| Commands | `experiments/commands/pqn_sweep.txt` |
| Runs | 60 = hidden 32, 128, 256 × standard and equivariant × continual and reinit × seeds 0–4 |
| Slurm job | 12227092 (`--time 3:00:00`) |
| Started / finished | Sat 11/28 23:56 – Sun 11/29 01:11 |
| Wall time per run | median 28 min, max 67 min (equivariant, hidden 256), on 21 compute nodes |
| Status | 60/60 finished, none missing, none rerun |
| Copied to laptop | rsync Sun 11/29; 60/60 finished, clean and at `f632a0a` checked after the copy |

## Trainability probe (laptop)

- Code: `scripts/trainability_probe.py`, first at `765c642` (`probe-v1`); target network
  pinned to hidden 64 with LayerNorm at `7990e99`, after which the main-grid probe results
  were checked and are identical
- Main grid: probed on the laptop Fri 11/27 (restarted once under `caffeinate` after an
  interruption at 25/60; all 60 probed)
- Blocks: probed on the laptop Fri 11/27 after `7990e99` (45/45)
- Width sweep: probed on the laptop Sun 11/29 (60/60), same code as the blocks

## Analysis

- Everything (5 analyses, 7 figures, 3 tables) regenerates with
  `python -m scripts.make_figures` (`f2e5ba1`; recovery figure added in `1d19d98`,
  cross-algorithm figure in `cf8aefb`, width figure in `3f9d6e3`), in 15–30 minutes
  from the logs
- A full rerun on Sat 11/28 reproduced every table byte-for-byte (fixed bootstrap seed).
  The freeze rerun on Tue 12/1 reproduced every existing figure and table byte-for-byte;
  the only new outputs were `fig_width` and the width rows of `table_blocks`
- Width sweep: 6 arms and 3 contrasts appended to `analyze_blocks` (`0092ab3`); the
  existing rows of `blocks_summary.csv` were checked unchanged (diff), and
  `scripts/plot_width.py` draws `fig_width`

## Known nondeterminism

- Runs are bitwise reproducible only on identical hardware: same-seed continual and reinit
  runs can differ on task 0 when they land on different nodes (floating-point differences
  that grow during RL training). The analysis never pairs runs by seed for this reason; each
  continual run is compared with the mean over reference seeds.

## Not run

- Acrobot: nominal check failed its pre-set rule (see `pilot_log.md`); dropped and stated
  as a limitation
- P2 extras (shrink-and-perturb, task-switch frequency, symmetry-breaking test): not run;
  listed as future work

## Archive

- Raw logs for all 165 runs plus pilots and smoke runs: `pqn-raw-logs-v1.0-paper.tar.gz`
  (221 MB), attached to the GitHub release `v1.0-paper` (private repo)
- SHA-256 `d7e7df4b983e6390c9a5c97ff3cdc6976e0e891fca9bc71fd86875c7e8b28ac9`
- Unpack at the repo root with `tar -xzf`; `python -m scripts.make_figures` then
  regenerates every figure and table