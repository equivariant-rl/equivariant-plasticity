# TODO: Write for SAC, copied from PQN to maintain general structure


# Analysis Plan: PQN Main grid

11/26/26
Pilot history: docs/pqn/pilot_log.md

## Question 
Do equivariant networks lose less plasticity than standard networks in continual RL, 
and is any benefit due to the architecture rather than to seeing reflected data?

## Testbed
`experiments/configs/pqn_main.yaml`: CartPole-v1, PQN, LayerNorm, hidden 64, epochs 4,
20 tasks x 300k steps, physics + reward shifts, action-label swap with p = 0.5. 
Chosen because no pilot setting showed plasticity loss in returns, while a pilot trainability
probe showed continual networks losing trainability relative to the reinit reference (2.2-2.6x by task 19).

## Conditions
standard, augment (standard network + reflection augmentation), equivariant.
Each runs continual and with a reinit reference of the same network kind (`reinit_per_task=network`).
Seeds 0-9 (unit of analysis = seed). Task sequence fixed (task_seed 0).

## Outcomes
- Primary: probe plasticity loss = mean over checkpoints after tasks 10-19 of log (probe loss continual / probe loss reinit), with fixed equivariant random targets on the reference states.
- Secondary: plasticity gap (1 - AUC continual / AUC reinit, mean over tasks 10-19); recovery time after action-flip switches; srank, dormant fraction, weight norm at task 19.
- Probe settings (targets, optimizer, fit steps, reference states) are fixed in `scripts/trainability_probe.py` and committed before any main-grid probe result is examined.

## Analysis
- Contrasts: delta_arch = equivariant - standard; delta_aug = equivariant - augment
- Sign convention: delta < 0 means the equivariant network loses less plasticity.
- IQM over seeds with 95% stratified bootstrap CIs (10,000 resamples); Holm correction over the two contrasts on the primary outcome.
- Diagnostics vs probe loss: correlation controlling for task index.
- Runs with git_dirty = true or without run_info.jsonl are excluded and rerun.
- (11/27/26) Before any main grid result, the reference for each continual seed is the mean over reinit seeds of the same condition (log probe loss for the probe; AUC for the gap), since reinit runs reseed at every switch and are not paired by seed. The bootstrap resamples continual and reinit runs separately. Two-sided p-values come from the bootstrap distribution of each contrast.

## Interpreting a null result
- A contrast whose 95% CI includes 0 is reported as "no detectable difference at 10 seeds", with the CI width, not as evidence of no effect. 
- If the standard network's probe plasticity loss is itself indistinguishable from 0, the architecture contrasts are not interpretable and are reported as such.

## Addendum: extra PQN blocks (11/27/26, written before any block run) 
Same testbed (`experiments/configs/pqn_main.yaml`), seeds 0-4, results in `results/pqn_blocks/<block>/`.

- `redo`: standard network + ReDo, `intervention_every=100000` global steps (3 resets per task), `redo_tau=0.025`. ReDo's batch is the most recent training states, not reflected. Reference: the main grid's standard reinit runs.
- `equiv_redo`: equivariant network + ReDo, same settings. Reference: the main grid's equivariant reinit runs.
- `ln_off`: standard and equivariant networks with `layer_norm=false`, each with its own reinit reference.
- `matched_compute`: standard network with `hidden=91` (about sqrt(2) x 64, so its cost per forward pass roughly matches the equivariant network's two passes), with its own reinit reference.
- `reinit_agent`: standard network with `reinit_per_task=agent`, a sensitivity check on the reference. The main grid's standard continual runs are rescored against it.

Outcome: the primary probe outcome of the main analysis. Contrasts, each IQM difference with a 95% bootstrap CI: 
redo - standard; equiv_redo - equivariant; with LayerNorm off, equivariant - standard; equivariant - matched_compute; and the standard probe outcome with the agent reference minus with the network reference.

These blocks are exploratory: no multiplicity correction, and no claim's based on them alone.

## Recovery time (11/27/26, written before main grid recovery times were computed)

Recovery time is measured from training episodes (`episodes.jsonl`, unshaped return, cut episodes dropped) as the global steps after a task switch until 10
consecutive episodes average at least 475. Training episodes include 
epsilon = 0.05 exploration, the same schedule for every condition. Ten
completed episodes are needed, so with 8 parallel environments the shortest 
measurable recovery is about 8,000 steps; this floor is reported. A switch
never re-solved within the task is assigned the full task length (300,000 steps) 
and counted.

Two numbers per seed, each averaged over tasks 10-19 on the log scale (log because
step counts are right-skewed):
- Recovery after flips (continual runs): mean log recovery steps over the switches that flip the action labels.
- Fresh-network learning speed (reinit runs, the confound check): mean log steps to reach 475 over all switches.

Both are reported as IQM over seeds with 95% bootstrap CIs per condition, with 
the contrasts equivariant - standard and equivariant - augment. Neither
is normalized by the reference: the probe and the gap already measure plasticity 
relative to a fresh network, so these two report raw recovery and raw 
learning speed side by side.

## Width sweep (11/28/26, written before any sweep run was launched)

Exploratory block: does the PQN result depend on network width? Hidden width
32, 128, and 256 (64 is the main grid; 91 is the matched-compute block), for
the standard and equivariant networks, continual and reinit per task, seeds 0-4
(60 runs). Same config, tasks, probe, and analysis window as the main grid; the
probe target network stays pinned at hidden 64.

Outcome: the primary probe outcome (tasks 10-19) per arm, each width measured
against fresh networks of the same width and kind. Contrasts: equivariant -
standard at each width, with 95% bootstrap CIs. Exploratory: 5 seeds, no
multiplicity correction, and decided after the main results were known, so it
can qualify the main result but not replace it.

Commands: experiments/commands/pqn_sweep.txt. Results: results/pqn_blocks/width_<h>/.