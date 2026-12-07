# PPO run log

DRAFT. What was run for the paper, when, where, and at which commit. Fill every `[ ]`
from the runs' own `provenance.yaml` and `run_info.jsonl` (or from git), not from memory.
The PPO grid was launched by Angie McGraw on the Explorer cluster; the analysis is
pre-set in `analysis_plan.md` and the pilots are in `pilot_log.md`.

## Environment (all runs)

- Machine: Northeastern Explorer cluster, Slurm `short` partition, CPU only [confirm]
- Software: [from `provenance.yaml`: Python, torch, gymnasium, numpy versions]
- Launch script: `experiments/run_grid.sh` (one Slurm array task per run)
- Dirty flag: [confirm all finished runs are `git_dirty: false`]

## Main grid (`results/ppo_main/`)

| | |
|---|---|
| Commit / tag | `3d957b5` (`grid-ppo-v1`) [confirm this is the commit the runs recorded] |
| Config | `experiments/configs/ppo_main.yaml`; commands in `experiments/commands/ppo_main.txt` |
| Runs | 60 = 3 conditions (standard, augment, equivariant) x 10 seeds x {continual, reinit per task} |
| Slurm jobs | [ ] |
| Started / finished | [ ] |
| Wall time per run | [ ] |
| Status | [N]/60 finished. The 10 augment + continual runs (seeds 0-9) crashed with NaN action probabilities and have no `run_info.jsonl`. |

### The 10 crashed runs

The analysis plan says runs without `run_info.jsonl` are excluded and rerun. These runs are
not rerun: with fixed seeds a rerun is expected to fail the same way, and the cause is
not yet established. They are reported as failures, not silently dropped.

| Seed | Task and step of the crash | Last weight norm / entropy / approx_kl before it |
|---|---|---|
| 0-9 | [from the Slurm `.err` and the run's `diagnostics.jsonl` / `train.jsonl`] | [ ] |

Cause: [not isolated. If no evidence is available, state only: all ten augment + continual
runs terminated with NaN action probabilities and the augment + reinit runs completed.
Conjecture, labeled as such: the standard actor trained on mirrored data sharpens and its
logits grow over many tasks until they overflow. The only supporting observation is a
single-seed 4-task pilot in which the augment run's approx_kl rose to 0.34 with clip
fraction 0.15, far above the other conditions (`pilot_log.md`).]

Consequence for the analysis: the contrast equivariant - augment (`delta_aug`) cannot be
computed for PPO from continual runs.

## Extra blocks (`results/ppo_blocks/`)

| | |
|---|---|
| Commit / tag | [ ] |
| Commands | `experiments/commands/ppo_blocks.txt` |
| Runs | 45 = ReDo (5), equivariant + ReDo (5), LayerNorm off (20), matched compute hidden 91 (10), agent reinit reference (5); seeds 0-4 |
| Slurm job | [ ] |
| Started / finished | [ ] |
| Status | [ ] |

## Analysis

- Run by: [Angie McGraw, on which commit] with `python -m scripts.make_figures --algo ppo`
- Probed network: the actor (`PROBE_NETWORK["ppo"] = "actor"`)
- Outputs: `paper/figures/*_ppo.pdf`, `paper/tables/*_ppo.tex`
