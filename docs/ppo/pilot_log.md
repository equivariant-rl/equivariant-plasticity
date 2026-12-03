# PPO pilot log

All runs below are single-seed checks run on a laptop, scratch output only (not in `results/`).
No main-grid run exists yet, and no probe result on a multi-task run was examined. Tuning used
task 0 only (one-task runs of 100k steps) plus short 4-task checks. The probe was run only on
the three one-task sanity runs, to confirm it works on PPO (probe loss about 0.001-0.002).

## 12/02/26

Config: `ppo_main.yaml` settings, seed 0, 100k steps per task, standard / augment / equivariant.

1. First version (joint gradient clip). All three conditions learn task 0 (final greedy return
   475-491 of 500). The critic is poorly fit: explained variance about 0, value loss 25-78,
   critic dormant fraction 0.47, critic effective rank about 1.5.
2. Clip actor and critic gradients separately. No change in the critic (adam rescales gradients,
   so the clip threshold barely changes the step). Kept: harmless, and avoids the critic's large
   gradient shrinking the actor's step.
3. Divide value targets by a fixed `value_scale` = 100 (critic outputs V / 100). All three
   conditions reach return 500 and hold it; critic dormant fraction 0.25-0.27, effective rank
   6.1-6.4 (was 0.47 and 1.5); actor effective rank 14-15 (was 7-10).
4. Explained variance went strongly negative at times (down to about -10). Logging `return_var`
   and `value_rmse` showed these coincide with return variance near 0 (solved task); value RMSE
   is 0.1-0.6 on returns up to 100. So it is a metric artifact. Explained variance is not used.
5. Four tasks, `task_seed` 0 (no action flips in the first four tasks): all conditions adapt
   within 10k steps of each physics change.
6. Four tasks, `task_seed` 1 (flip at task 1, flip back at task 2): return collapses to about
   6-31 at each flip, as expected (a flip is a task change, not a symmetry of the policy). Greedy
   eval recovers to 450+ within 10-30k steps for standard and equivariant; the augment run was
   slower (about 70k steps after the first flip, 100k after the second). One seed: not evidence
   of a difference.
7. Block commands smoke-tested for two tasks of 20k steps: ReDo (standard and equivariant, resets
   logged for both actor and critic), layer_norm=false, hidden=91, and both reinit modes all
   run to completion.

Bugs found and fixed along the way:
- `scripts/trainability_probe.py` built its fixed target network from the run's `algo_kwargs`,
  which PQN rejects for another algorithm's keys. It now clears `algo_kwargs` for that network
  (targets unchanged, since kwargs do not affect weights).
- `src/analysis/load.py` kept only `net == "q"` diagnostics, so PPO's diagnostics tables would
  have been empty. It now uses a per-algorithm network (`DIAGNOSTIC_NETWORK`: pqn -> q, ppo -> actor).
