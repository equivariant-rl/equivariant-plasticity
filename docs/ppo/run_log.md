# PPO run log

What was run for the paper, when, where, and at which commit. Values below are read from
the runs' own `provenance.yaml` and `run_info.jsonl`, from the analysis CSVs, or from git.
The PPO grid was launched by Angie McGraw on the Explorer cluster on Mon 12/7. The
pre-set analysis is in `analysis_plan.md`; pilots are in `pilot_log.md`. The raw logs are
the GitHub release `grid-ppo-v1` ("PPO raw logs (grid-ppo-v1, not final)",
`ppo-raw-logs-grid-ppo-v1.tar.gz`, 125 MB; unpack into `results/`).

## Environment (all runs)

- Machine: Northeastern Explorer cluster, Slurm, CPU only
- Software: Python 3.12.16, torch 2.14.1, gymnasium 1.4.0, numpy 2.5.5 (`environment.yml`)
- Launch script: `experiments/run_grid.sh` (one Slurm array task per run)
- All 105 runs are at commit `3d957b5` (`grid-ppo-v1`) and clean (`git_dirty: false`)

## Main grid (`results/ppo_main/`)

| | |
|---|---|
| Commit / tag | `3d957b5` (`grid-ppo-v1`) |
| Config | `experiments/configs/ppo_main.yaml`; commands in `experiments/commands/ppo_main.txt` |
| Runs launched | 60 = 3 conditions (standard, augment, equivariant) x 10 seeds x {continual, reinit per task} |
| Slurm job | 12473101 (60 array tasks) |
| Finished | Mon 12/7 12:06 - 12:27 (cluster local time) |
| Wall time per run | median 17 min, max 27 min (finished runs) |
| Status | 50/60 finished. Standard and equivariant, continual and reinit: 40/40 finished, probed, analysed. Augment reinit: 10/10 finished and probed, held out of the analysis. Augment continual: 0/10 finished (crashed, below). |

The 40 standard and equivariant runs are in `results/ppo_main/`. The 20 augment runs were
moved to `results/ppo_hold_aug/{continual,reinit}/` and are not part of any reported
number. The augment reinit runs are not reported because the augmented continual arm,
which they serve as the reference for, did not finish, and because they show the same
instability (below).

### The 10 augment + continual runs (`results/ppo_hold_aug/continual/`)

All ten (seeds 0-9) crashed with NaN policy probabilities and have no `run_info.jsonl`.
They are not rerun. The analysis plan says runs without `run_info.jsonl` are excluded and
rerun, but with fixed seeds a rerun is expected to fail the same way, and rescuing the arm
would mean changing PPO after seeing results. They are reported as a failure, with this
evidence, not silently dropped. The Slurm error logs were not part of the release, so the
crash step below is the last logged training step, not the step of the exception.

| Seed | Last logged step | Checkpoints saved (tasks completed) | First log with approx_kl > 1 | Entropy at last log |
|---|---|---|---|---|
| 0 | 1,182,000 | 3 | 296,000 | 0.008 |
| 1 | 1,156,000 | 3 | 330,000 | 0.009 |
| 2 | 1,094,000 | 3 | 318,000 | 0.013 |
| 3 | 1,138,000 | 3 | 150,000 | 0.015 |
| 4 | 1,096,000 | 3 | 278,000 | 0.030 |
| 5 | 968,000 | 3 | 296,000 | 0.019 |
| 6 | 980,000 | 3 | 372,000 | 0.004 |
| 7 | 1,200,000 | 4 | 280,000 | 0.005 |
| 8 | 1,196,000 | 3 | 304,000 | 0.005 |
| 9 | 1,516,000 | 5 | 340,000 | 0.002 |

Evidence (computed from the logs; seeds 0-9 of each arm, steps up to 1.2M for the KL and
entropy comparison):

| Arm | Median of each run's max approx_kl | Runs with any approx_kl > 1 | Median of each run's min entropy |
|---|---|---|---|
| Augment, continual (crashed) | 9.6e23 (max 3.4e32) | 10/10 | 0.004 |
| Augment, reinit (finished) | 190 (max 3.4e6) | 10/10 | 0.030 |
| Standard, continual | 0.06 | 0/10 | 0.056 |
| Equivariant, continual | 0.04 | 0/10 | 0.030 |

Over the full runs the largest approx_kl in any standard or equivariant continual run is
0.43. Actor weight norm in the crashed runs stays at 20-26 (no weight blow-up).

Mirrored samples, from each run's end-of-task-2 checkpoint on 256 reference states
(the log-probability of a sampled action's mirror under the actor, against the log-probability
of the sampled action itself):

| Arm | Entropy | Worst log-prob of a sampled action | Worst log-prob of its mirror | Fraction of mirrors below -10 |
|---|---|---|---|---|
| Augment, continual | 0.006 | -1.5 | -341.5 | 0.415 |
| Augment, reinit | 0.025 | -8.1 | -75.6 | 0.195 |
| Standard, continual | 0.051 | -4.4 | -11.0 | 0.001 |
| Equivariant, continual | 0.035 | -4.3 | -4.3 | 0.000 |

Interpretation (a diagnosis from these statistics, not a direct observation): the mirror
of an action sampled by the policy has near-zero probability under the augmented standard
actor, so mirrored samples are not draws from the current policy. Their importance ratio
can be enormous (float32 overflows `exp` at about 89), and for a negative advantage the
clipped PPO objective does not bound the loss, so the gradient explodes and the weights
become NaN. The infinite gradient itself was not observed. The augment reinit runs
diverge the same way but finish because every task starts from fresh weights.

Consequence for the analysis: the contrast equivariant - augment (`delta_aug`) cannot be
computed for PPO, so the primary p-value is not Holm-corrected over two contrasts
(`p_holm` equals `p` in `summary.csv`).

## Extra blocks (`results/ppo_blocks/`)

| | |
|---|---|
| Commit / tag | `3d957b5` (`grid-ppo-v1`) |
| Commands | `experiments/commands/ppo_blocks.txt` |
| Runs | 45 = ReDo (5), equivariant + ReDo (5), LayerNorm off (20), matched compute hidden 91 (10), agent reinit reference (5); seeds 0-4 |
| Slurm job | 12473102 |
| Finished | Mon 12/7 12:19 - 12:41 |
| Wall time per run | median 15 min, max 17 min |
| Status | 45/45 finished and probed |

These blocks use only standard and equivariant networks, so the missing augment arm does
not affect them.

## Analysis

- Main CSVs in the release (`summary.csv`, `recovery_summary.csv`, `diagnostics_summary.csv`,
  `equivariance.csv`, per-seed files) were produced by Angie McGraw with
  `python -m scripts.make_figures --algo ppo`.
- Probed network: the actor (`PROBE_NETWORK["ppo"] = "actor"`).
- Headline numbers (10 seeds each, IQM [95% bootstrap CI]): probe plasticity loss
  standard 0.756 [0.702, 0.814], equivariant 0.573 [0.484, 0.706], difference -0.183
  [-0.289, -0.042], p = 0.021 (not Holm-corrected, one contrast); plasticity gap difference
  -0.011 [-0.026, 0.031], p = 0.35; recovery after flips 53.4k vs 35.9k steps (ratio 0.67
  [0.57, 0.88]); fresh-network learning speed 30.1k vs 21.1k steps (ratio 0.70 [0.66, 0.74]).
- All 400 equivariant checkpoints are exactly equivariant (relative error 0, action
  agreement 1).
- The release is labelled "not final": these numbers should be re-read from the final CSVs
  before submission.
- Outputs: `paper/figures/*_ppo.pdf`, `paper/tables/*_ppo.tex`.
