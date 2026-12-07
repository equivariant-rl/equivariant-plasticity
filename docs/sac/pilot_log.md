# SAC Pilot Log

All runs below are single-seed checks on CartPole-v1. These are pilot runs used to establish a working SAC configuration and investigate training instability, not reported experimental results. No main-grid results are included.

The initial pilots use one-task runs of 100k steps. Each run uses a standard MLP with LayerNorm unless otherwise noted. Comparisons across different seeds are descriptive, not controlled estimates of hyperparameter effects.

## 12/03/26

Config: Discrete SAC (`sac_discrete`), CartPole-v1, standard network, LayerNorm enabled, 100k steps, 8 environments, swap probability 0.5.

1. **Baseline, seed 0.** SAC learns initially but does not solve the task. Mean return peaks at 167.6 (20k) and finishes at 144.4. Actor effective rank increases from approximately 7.54 to 15.02; critic effective ranks increase from approximately 7.3–7.6 to 8.65. Actor dormant fraction decreases to 0.078. Replay buffer reaches capacity.
2. **Add entropy instrumentation, seed 1.** No intentional hyperparameter changes. Performance is highly unstable: return reaches 422.2 at 10k, then declines and finishes at 172.0. Policy entropy remains approximately 0.38–0.49 nats (maximum for two actions is 0.693). There is no evidence of sustained entropy collapse.
3. **Inspect critic behavior.** Critic losses show intermittent spikes but no sustained divergence in the inspected records. At 100k, Q1/Q2 losses are 0.383/0.503. Critic effective ranks are 8.20/8.80, compared with actor effective rank 14.85. Critic weight norms increase during later training. No Monte Carlo Q-value RMSE was collected, so critic prediction accuracy cannot be established from these measurements.
4. **Proposed critic-LR test.** The next hypothesis was that more conservative critic updates might improve stability. Intended change: critic learning rate 0.0003 → 0.0001, keeping all other settings fixed.

## 12/06/26

5. **Pilot 3, attempt 1: critic-LR override failed (seed 2).** The terminal configuration check showed `critic_lr: 0.0003`, rather than the intended 0.0001. The run is invalid as a critic-learning-rate experiment, but can be treated as another baseline-seed observation. Its output directory was renamed to `results/INVALID_pilot3_critic_lr_not_applied_baseline_s2`. Cause of the override failure remains to be identified.
6. **Lower both learning rates, seed 3.** Actor and critic learning rates both reduced to 0.0001. Return reaches 275.2 at 20k and peaks at 280.4 at 30k, then fluctuates and finishes at 230.8. This is the highest final return among the four pilot runs, although the improvement over the seed-2 baseline observation is small.
7. **Inspect entropy and critic losses under lower learning rates.** Final entropy is 0.357 nats, with approximately 0.34–0.38 during the final 20k steps. A critic-loss spike occurs at 86k (Q1/Q2: 1.497/1.257), but both subsequently decrease. No sustained critic-loss divergence is observed.
8. **Compare representations.** At 100k, actor effective rank is 14.10, compared with 8.77 for Q1 and 8.37 for Q2. Dormant fractions are 0.063, 0.086, and 0.133, respectively. The actor continues to have a richer representation than either critic, but there is no evidence of widespread network dormancy.

## Pilot summary

| Pilot | Seed | Configuration | Peak return | Final return | Status |
|---|---:|---|---:|---:|---|
| 1 | 0 | Baseline, LR 3e-4 | 167.6 | 144.4 | Completed |
| 2 | 1 | Baseline + entropy instrumentation | 422.2 | 172.0 | Completed |
| 3 | 2 | Intended critic LR 1e-4; override failed | 281.0 | 225.2 | Invalid for LR hypothesis; baseline observation |
| 4 | 3 | Actor and critic LR 1e-4 | 280.4 | 230.8 | Completed |

## Conclusions

- SAC learns useful CartPole behavior, but performance is unstable and does not reliably reach the target return of approximately 475.
- Policy entropy remains moderate during training. Sustained entropy collapse is not supported as the primary explanation for performance degradation.
- Critic losses exhibit intermittent spikes, but the available measurements do not establish persistent critic divergence.
- Actor effective rank remains substantially higher than critic effective rank. Critic representations may be a limitation, but this has not been established as the cause of instability.
- Reducing both actor and critic learning rates to 1e-4 produces a higher final return in the tested seed, but the comparison is confounded by seed variation and the simultaneous change to both learning rates.
- The critic-only learning-rate hypothesis remains untested because the Pilot 3 override was not applied.

**Pilot status:** Preliminary SAC baseline established. The tested configurations learn, but none reliably solves CartPole. The pilot results do not establish a confirmed stabilizing hyperparameter change.

No further implementation changes are planned before the main experiment.

## Reproducibility

| Pilot | Commit | Result directory |
|---|---|---|
| 1 | `4521f29ebb31f0395b4d9159f79b957107b9a85d` | `results/CartPole-v1_sac_discrete_standard_ln_swap0.5_s0` |
| 2 | `cc58b4544c75021612ba71d8359f6d7bc4fb6c69` | `results/CartPole-v1_sac_discrete_standard_ln_swap0.5_s1` |
| 3 | - | `results/INVALID_pilot3_critic_lr_not_applied_baseline_s2` |
| 4 | - | `results/CartPole-v1_sac_discrete_standard_ln_swap0.5_s3` |

All recorded runs used separate output directories. Pilot 1 and Pilot 2 have clean Git working trees recorded in their provenance.

Relevant inspected files include `eval.jsonl`, `train.jsonl`, `diagnostics.jsonl`, `config.yaml`, and `provenance.yaml` where available.