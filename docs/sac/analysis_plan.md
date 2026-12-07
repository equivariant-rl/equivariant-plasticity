# Analysis Plan: SAC Discrete Main grid

12/01/26

Pilot history: `docs/sac_discrete/pilot_log.md`

Follows the PQN and PPO plans (`docs/pqn/analysis_plan.md`, `docs/ppo/analysis_plan.md`) so the algorithms can be compared side by side. Only SAC-specific differences are spelled out; everything not mentioned follows the shared analysis protocol.

## Question

Do equivariant networks lose less plasticity than standard networks in continual RL, and is any benefit due to the architecture rather than to seeing reflected data?

Asked here for discrete Soft Actor-Critic (SAC Discrete), as one panel of the cross-algorithm comparison.

## Testbed

`experiments/configs/sac_main.yaml`: CartPole-v1, discrete SAC, 20 tasks x 300k steps, physics + reward shifts, action-label swap with p = 0.5.

The shared task sequence, task lengths, environments, diagnostics, and evaluation follow the PQN and PPO configurations. SAC-specific algorithm and update settings are defined in `sac_main.yaml`.

The SAC configuration is held fixed across the three network conditions. The only intended differences between conditions are network architecture and reflection augmentation.

## Conditions

standard, augment (standard network + reflection augmentation), equivariant.

Each runs continually and with a reinit reference of the same network kind (`reinit_per_task=network`), which reinitializes the network at every task switch.

Seeds 0-9 (unit of analysis = seed). Task sequence fixed (`task_seed=0`).

The three conditions are:

- `standard`: standard network (`network=standard`).
- `augment`: standard network trained with reflection augmentation (`augment=true`).
- `equivariant`: equivariant network (`network=equivariant`).

Each condition has a continual run and a corresponding reinit run. The reinit runs provide the fresh-network reference for measuring plasticity loss.

The main grid consists of 60 runs: 3 conditions x 2 training modes x 10 seeds.

## Outcomes

Identical to the PQN and PPO plans, with the primary trainability probe applied to the actor (policy logits).

- Primary: probe plasticity loss = mean over checkpoints after tasks 10-19 of log (probe loss continual / probe loss reinit), with fixed equivariant random targets on the reference states.
- Secondary: plasticity gap (1 - AUC continual / AUC reinit, mean over tasks 10-19); recovery time after action-flip switches; srank, dormant fraction, and weight norm at task 19.

Probe settings (targets, optimizer, fit steps, reference states) are fixed in `scripts/trainability_probe.py` and committed before any SAC main-grid probe result is examined.

The primary probe tests actor trainability, rather than using critic fit as a proxy for policy plasticity. Critic diagnostics are reported descriptively in the appendix and are not part of the primary architecture contrasts.

## Analysis

Identical to the PQN and PPO plans:

- Contrasts: delta_arch = equivariant - standard; delta_aug = equivariant - augment.
- Sign convention: delta < 0 means the equivariant network loses less plasticity.
- IQM over seeds with 95% stratified bootstrap CIs (10,000 resamples).
- Holm correction over the two contrasts on the primary outcome.
- Diagnostics vs probe loss: correlation controlling for task index.
- Runs with `git_dirty = true` or without `run_info.jsonl` are excluded and rerun.

The reference for each continual seed is the mean over reinit seeds of the same condition (log probe loss for the probe; AUC for the gap), since reinit runs reseed at every switch and are not paired by seed.

The bootstrap resamples continual and reinit runs separately. Two-sided p-values come from the bootstrap distribution of each contrast.

## Interpreting a null result

Identical to the PQN and PPO plans.

A contrast whose 95% CI includes 0 is reported as "no detectable difference at 10 seeds", alongside the CI width, rather than as evidence of no effect.

If the standard network's probe plasticity loss is itself indistinguishable from 0, the architecture contrasts are not interpretable and are reported as such.

## Addendum: extra SAC Discrete blocks

12/07/26

Same testbed (`experiments/configs/sac_main.yaml`), seeds 0-4, results in `results/sac_blocks/<block>/`.

Five exploratory blocks are run:

- `redo`: standard network with ReDo (`intervention=redo`, `intervention_every=100000` global steps). Continual runs only. ReDo uses the most recent training states, not reflected. Reference: the main grid's standard reinit runs.
- `equiv_redo`: equivariant network with ReDo, using the same intervention frequency. Continual runs only. Reference: the main grid's equivariant reinit runs.
- `ln_off`: standard and equivariant networks with `layer_norm=false`, each with its own reinit reference.
- `matched_compute`: standard network with `hidden=91`, approximately matching the forward-pass compute of the equivariant network's two passes. Has its own reinit reference.
- `reinit_agent`: standard network with `reinit_per_task=agent`, providing a sensitivity check on the reference. The main grid's standard continual runs are rescored against this reference.

The `reinit_agent` runs use `n_tasks=20` and `steps_per_task=300000`.

Outcome: the primary actor probe outcome of the main analysis. Contrasts, each reported as an IQM difference with a 95% bootstrap CI:

- redo - standard
- equiv_redo - equivariant
- with LayerNorm off, equivariant - standard
- equivariant - matched_compute
- standard probe outcome with the agent reference minus with the network reference

For the ReDo blocks, the main grid's reinit references are used rather than additional ReDo reinit runs.

These blocks are exploratory: no multiplicity correction, and no claim is based on them alone.

## Recovery time

Same definition as the PQN and PPO plans.

Recovery time is measured from training episodes (`episodes.jsonl`, unshaped return, cut episodes dropped) as the global steps after a task switch until 10 consecutive episodes average at least 475.

A switch never re-solved within the task is assigned the full task length (300,000 steps) and counted.

Two numbers per seed, each averaged over tasks 10-19 on the log scale:

- Recovery after flips (continual runs): mean log recovery steps over the switches that flip the action labels.
- Fresh-network learning speed (reinit runs, the confound check): mean log steps to reach 475 over all switches.

Both are reported as IQM over seeds with 95% bootstrap CIs per condition, with contrasts equivariant - standard and equivariant - augment.

Neither is normalized by the reference: the probe and the gap already measure plasticity relative to a fresh network, so these two report raw recovery and raw learning speed side by side.

The minimum measurable recovery time is determined by the requirement for 10 completed episodes and the number of parallel environments. This floor is reported.

## Width sweep

No width sweep is included in the current SAC Discrete analysis plan.

If a width sweep is conducted, it will be specified in a dated addendum before any sweep runs are launched.

## Not part of the analysis

SAC-specific training diagnostics that are not part of the predefined primary or secondary outcomes will be reported descriptively rather than used to introduce additional confirmatory contrasts.

Commands: `experiments/commands/sac_main.txt` (60 runs), `experiments/commands/sac_blocks.txt` (40 runs).