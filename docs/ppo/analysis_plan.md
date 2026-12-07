# Analysis Plan: PPO Main grid

12/02/26
Pilot history: docs/ppo/pilot_log.md
Follows the PQN plan (docs/pqn/analysis_plan.md) so the algorithms can be compared side
by side. Only the differences are spelled out; everything not mentioned is identical.

## Question
Do equivariant networks lose less plasticity than standard networks in continual RL,
and is any benefit due to the architecture rather than to seeing reflected data? Asked
here for an on-policy actor-critic (PPO), as one panel of the cross-algorithm comparison.

## Testbed
`experiments/configs/ppo_main.yaml`: CartPole-v1, PPO, LayerNorm, hidden 64, 20 tasks x
300k steps, physics + reward shifts, action-label swap with p = 0.5. Every shared setting
(tasks, steps, envs, diagnostics, evaluation) is identical to `pqn_main.yaml`; only `algo`
and `algo_kwargs` differ.

PPO settings: Adam (lr 3e-4, eps 1e-5), rollout 128 steps x 8 envs, 4 epochs, 4 minibatches,
GAE (gamma 0.99, lambda 0.95), clip 0.2, entropy coefficient 0.01, value coefficient 0.5,
gradient-norm clip 0.5 applied to the actor and the critic separately, advantages normalized
per minibatch. No learning-rate annealing: the settings are held constant across tasks.
The critic is trained on returns divided by a fixed constant, `value_scale` = 100, so its
output stays near 1 (returns reach about 100).

These settings were fixed on task 0 alone and on short checks, before any main-grid run
(see docs/ppo/pilot_log.md). The choice of `value_scale` was made because, without it, the
critic could not reach the return scale in a task's step budget (explained variance about
0, effective rank about 1.5 after one task), which would have made the critic's
diagnostics reflect that artifact and not plasticity.

## Conditions
standard, augment (standard network + reflection augmentation), equivariant.
Each runs continual and with a reinit reference of the same network kind
(`reinit_per_task=network`, which replaces the actor, the critic, and the optimizer).
Seeds 0-9 (unit of analysis = seed). Task sequence fixed (task_seed 0).

"Equivariant" makes the actor equivariant (logits permute under reflection) and the critic
invariant (value unchanged under reflection). Augmentation adds the mirrored copy of every
rollout sample with the same advantage and return. Both networks of an agent are always the
same kind (no actor-only or critic-only variant is run).

## Outcomes
Identical to the PQN plan, computed on the **actor** (the policy logits), which is the
network the trainability probe tests.
- Primary: probe plasticity loss = mean over checkpoints after tasks 10-19 of log (probe loss continual / probe loss reinit), with fixed equivariant random targets on the reference states.
- Secondary: plasticity gap (1 - AUC continual / AUC reinit, mean over tasks 10-19); recovery time after action-flip switches; srank, dormant fraction, weight norm at task 19.
- Probe settings are fixed in `scripts/trainability_probe.py` and were fixed before any PPO probe. The probe must use the policy: the critic has one output and is invariant under mirroring, so it cannot fit the probe's equivariant targets.
- The critic's diagnostics (srank, erank, dormant fraction, weight norm) are logged for every run and reported descriptively in the appendix. They are not part of any contrast.

## Analysis
Identical to the PQN plan: contrasts delta_arch = equivariant - standard and delta_aug =
equivariant - augment; delta < 0 means the equivariant network loses less plasticity; IQM over
seeds with 95% stratified bootstrap CIs (10,000 resamples); Holm correction over the two
contrasts on the primary outcome; the reference for each continual seed is the mean over reinit
seeds of the same condition; runs with git_dirty = true or without run_info.jsonl are excluded
and rerun.

## Interpreting a null result
Identical to the PQN plan. In addition: if PPO's standard network shows no probe plasticity
loss, the architecture contrasts are not interpretable for PPO and are reported as such.

## Addendum: extra PPO blocks (written before any block run)
Same testbed, seeds 0-4, results in `results/ppo_blocks/<block>/`; the same five blocks and
settings as the PQN addendum (`redo`, `equiv_redo`, `ln_off`, `matched_compute` with hidden 91,
`reinit_agent`), listed in `experiments/commands/ppo_blocks.txt`.

PPO specifics:
- ReDo resets dormant neurons in both the actor and the critic (the runner applies it to every network the algorithm exposes), every 100,000 global steps with `redo_tau` = 0.025, using the most recent training states.
- `ln_off` removes LayerNorm from the actor and the critic. Unlike PQN, PPO does not rely on LayerNorm for stability, so this is a plain ablation.
- `matched_compute` gives the standard actor and critic hidden width 91.
- Outcome and contrasts are those of the PQN addendum, on the actor.

These blocks are exploratory: no multiplicity correction, and no claim is based on them alone.

## Recovery time
Same definition as the PQN plan: global steps after a task switch until 10 consecutive
unshaped training episodes average at least 475, cut episodes dropped, averaged over tasks
10-19 on the log scale, with a switch never re-solved assigned the full task length.

PPO difference: training episodes are sampled from the stochastic policy (there is no
epsilon-greedy exploration), so training returns can sit below the greedy returns, and the
475 threshold may be reached later than the greedy policy would reach it. The same applies to
every condition. Both numbers per seed (recovery after flips in continual runs; fresh-network
learning speed in reinit runs) are reported as in the PQN plan, side by side and not normalized.

## Width sweep
Optional and not planned for PPO. If run, it will be pre-specified in an addendum before launch.

## Not part of the analysis
The explained variance of the critic is not used: when a task is solved, returns barely vary and
the ratio is unstable. The critic's value RMSE (logged as `value_rmse`, in return units) is the
fit measure to report.

Commands: experiments/commands/ppo_main.txt (60 runs), experiments/commands/ppo_blocks.txt (45 runs).

## Addendum: augment arm not completed (12/07/26, written after the grid ran)

The ten augment + continual runs (seeds 0-9) crashed with NaN policy probabilities, between
tasks 3 and 5. This deviates from the plan above in three ways, all forced by the failure:

- The plan says runs without `run_info.jsonl` are excluded and rerun. They are not rerun:
  with fixed seeds a rerun is expected to fail the same way, and rescuing the arm would
  change PPO after seeing results. The ten runs are kept, as failures, in
  `results/ppo_hold_aug/continual/` and reported with their evidence
  (`run_log.md`).
- The ten augment + reinit runs finished but are held out and not reported, because they
  are the reference for an arm that did not finish, and they show the same instability.
- The contrast `delta_aug` = equivariant - augment cannot be computed for PPO. The primary
  outcome therefore has one contrast (`delta_arch`), so the Holm correction over two
  contrasts reduces to the uncorrected p-value, and the PPO main table says so. The PPO
  question of whether any benefit is architectural, and not due to seeing reflected data, is
  left open.

Everything else is as planned: standard and equivariant, continual and reinit, seeds 0-9;
the five blocks, with standard and equivariant networks only (the blocks do not use the
augment arm); the probe on the actor; the outcomes and contrasts above.
