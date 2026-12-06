# Experiment Pilot Log

## Pilot 1 — Baseline Discrete SAC

**Date:** 2026-12-03  
**Environment:** CartPole-v1  
**Algorithm:** SACDiscrete (`sac_discrete`)  
**Network:** Standard, layer normalization enabled  
**Seed:** 0  
**Git commit:** `4521f29ebb31f0395b4d9159f79b957107b9a85d`  
**Git working tree:** Clean  
**Result directory:** `results/CartPole-v1_sac_discrete_standard_ln_swap0.5_s0`

### Configuration

| Setting | Value |
|---|---:|
| Training steps | 100,000 |
| Vector environments | 8 |
| Replay buffer | 100,000 |
| Batch size | 256 |
| Learning starts | 1,000 |
| Discount (`gamma`) | 0.99 |
| Target update (`tau`) | 0.005 |
| Entropy coefficient (`alpha`) | 0.2, fixed |
| Actor learning rate | 0.0003 |
| Critic learning rate | 0.0003 |
| Updates per step | 1 |
| Swap probability | 0.5 |
| Evaluation episodes | 5 |

### Evaluation results

| Global steps | Mean return |
|---:|---:|
| 0 | 9.2 |
| 10,000 | 132.8 |
| 20,000 | 167.6 |
| 30,000 | 143.6 |
| 40,000 | 132.4 |
| 50,000 | 136.8 |
| 60,000 | 134.4 |
| 70,000 | 133.8 |
| 80,000 | 143.2 |
| 90,000 | 136.8 |
| 100,000 | 144.4 |

**Best observed mean return:** 167.6 at 20,000 steps  
**Final mean return:** 144.4 at 100,000 steps  
**Initial mean return:** 9.2

### Diagnostic observations

- The policy learned initially, then performance declined after its 20k-step peak.
- Final evaluation episodes were tightly grouped between 140 and 148.
- The entropy coefficient remained fixed at 0.2.
- Replay buffer reached its configured capacity of 100,000.
- Actor effective rank increased from approximately 7.54 to 15.02.
- Critic effective ranks increased more modestly, from approximately 7.3–7.6 to 8.65.
- Actor mean dormant fraction decreased from approximately 0.258 to 0.078.
- No evidence of widespread network dormancy.

### Interpretation

The baseline SAC implementation learns useful behavior, but does not approach the target return of approximately 475. Performance peaks early and then settles at a substantially lower level.

The current logs do not include policy entropy or Monte Carlo critic-fit error (`q_mc_rmse`), so these cannot yet be used to explain the plateau.

### Decision

**Pilot status:** Completed; baseline established.

Do not launch a parameter grid yet. First inspect the SAC update implementation and the runner's update cadence. Then select one tuning variable, change only that variable, and run a comparable pilot.

### Next investigation

1. Inspect how `algo.update()` and `algo.observe()` are called.
2. Confirm how many gradient updates occur per environment step.
3. Inspect how the actor loss and critic losses are calculated.
4. Determine whether policy entropy and critic-fit diagnostics can be logged.
5. Choose one tuning change for Pilot 2.

### Reproducibility

The run's `provenance.yaml` records the clean Git commit and software versions. Preserve the result directory and do not overwrite it.


## Pilot 2 — SAC entropy and representation diagnostics

**Date:** December 3, 2026  
**Run:** `results/CartPole-v1_sac_discrete_standard_ln_swap0.5_s1`  
**Algorithm:** Discrete SAC (`sac_discrete`)  
**Seed:** 1  
**Environment:** CartPole-v1  
**Training steps:** 100,000  
**Git commit:** `cc58b4544c75021612ba71d8359f6d7bc4fb6c69`  
**Git working tree:** Clean (`git_dirty: false`)

### 1. Purpose

Pilot 2 repeated the SAC baseline with policy entropy instrumentation enabled.

The goal was to investigate whether the performance degradation observed in Pilot 1 was associated with policy entropy collapse. The run also collected representation diagnostics to compare the actor and two critics.

No SAC hyperparameters were intentionally changed from Pilot 1. The random seed changed from 0 to 1.

### 2. Configuration

| Parameter | Value |
|---|---:|
| Algorithm | `sac_discrete` |
| Tasks | 1 |
| Steps per task | 100,000 |
| Number of environments | 8 |
| Replay buffer size | 100,000 |
| Batch size | 256 |
| Learning starts | 1,000 |
| Gamma | 0.99 |
| Tau | 0.005 |
| Alpha | 0.2 |
| Actor learning rate | 0.0003 |
| Critic learning rate | 0.0003 |
| Updates per step | 1 |
| Evaluation episodes | 5 |
| Diagnostic interval | 10,000 |
| Training log interval | 2,000 |
| Seed | 1 |

### 3. Evaluation results

| Global step | Mean return |
|---:|---:|
| 0 | 9.2 |
| 10,000 | 422.2 |
| 20,000 | 184.0 |
| 30,000 | 205.8 |
| 40,000 | 197.4 |
| 50,000 | 174.2 |
| 60,000 | 186.8 |
| 70,000 | 159.6 |
| 80,000 | 252.0 |
| 90,000 | 229.8 |
| 100,000 | 172.0 |

**Best observed evaluation:** 422.2 at 10,000 steps.

At 10k, two of the five evaluation episodes reached the 500-step episode cap. However, the performance was not sustained. The final evaluation mean was 172.0.

The run showed rapid initial learning followed by substantial degradation and fluctuation.

### 4. Policy entropy

Entropy was measured as the mean categorical policy entropy over the actor's training minibatch:

`H(pi) = -mean(sum(pi(a|s) * log(pi(a|s))))`

For CartPole's two discrete actions, maximum entropy is approximately 0.693 nats.

Observed entropy values generally remained between approximately 0.38 and 0.49 nats.

| Observation | Entropy |
|---|---:|
| 12k | 0.472 |
| 20k | 0.385 |
| 40k | 0.412 |
| 50k | 0.424 |
| 60k | 0.424 |
| 80k | 0.467 |
| 100k | 0.426 |

Alpha remained fixed at 0.2 throughout training.

**Interpretation:** There is no evidence of a sustained collapse toward a deterministic policy. Entropy remained moderate even as evaluation performance deteriorated. Simple entropy collapse is therefore not currently supported as the primary explanation for instability.

The entropy measurement is taken on training minibatches, not on a fixed evaluation-state distribution.

### 5. Critic losses

Critic losses were usually relatively modest, but intermittent spikes occurred:

| Global step | Q1 loss | Q2 loss |
|---:|---:|---:|
| 50k | 1.844 | 2.185 |
| 58k | 1.237 | 1.405 |
| 72k | 1.055 | 1.074 |
| 100k | 0.383 | 0.503 |

These spikes suggest intermittent critic prediction instability, but do not establish persistent divergence.

No Monte Carlo Q-value RMSE (`q_mc_rmse`) was collected in this pilot.

### 6. Representation diagnostics

At 100k steps:

| Metric | Actor | Q1 | Q2 |
|---|---:|---:|---:|
| Effective rank | 14.85 | 8.20 | 8.80 |
| Stable rank | 50 | 45 | 44 |
| Mean dormant fraction | 0.078 | 0.133 | 0.133 |
| Weight norm | 17.47 | 19.05 | 19.31 |

Between 60k and 100k:

- Actor effective rank increased from 12.55 to 14.85.
- Q1 effective rank decreased from 8.57 to 8.20.
- Q2 effective rank decreased from 9.31 to 8.80.
- Critic weight norms increased.
- Critic dormant fractions remained around 12–13%.

**Interpretation:** The actor's representation became progressively richer, while critic effective ranks remained lower and declined slightly. Critic weight norms continued increasing.

This is consistent with a possible critic representation limitation, but does not prove critic collapse or identify its cause. Dormant fractions were not extreme.

### 7. Comparison with Pilot 1

| Metric | Pilot 1 (seed 0) | Pilot 2 (seed 1) |
|---|---:|---:|
| Final return | 144.4 | 172.0 |
| Best observed return | 167.6 | 422.2 |
| Final alpha | 0.2 | 0.2 |
| Entropy instrumentation | No | Yes |

Both runs showed substantial performance instability.

Because the runs used different random seeds, their differences cannot be attributed to entropy instrumentation. The entropy calculation is detached from the actor loss and does not change the optimization objective.

### 8. Conclusions

1. SAC learns useful behavior initially, but performance is not reliably maintained over 100k steps.
2. Policy entropy does not appear to collapse during training.
3. Critic losses show occasional spikes, although persistent divergence is not established.
4. Actor effective rank increases while critic effective ranks remain comparatively low and decline slightly.
5. Critic weight norms increase throughout the later part of training.
6. More targeted critic diagnostics and controlled learning-rate experiments are warranted.

### 9. Proposed Pilot 3

**Hypothesis:** More conservative critic updates may improve training stability.

Change only:

| Parameter | Pilot 2 | Pilot 3 |
|---|---:|---:|
| Critic learning rate | 0.0003 | 0.0001 |

Keep all other hyperparameters unchanged, including actor learning rate, alpha, update ratio, replay buffer, batch size, and training duration.

Use a new seed and a separate output directory.

Track:

- Evaluation return at every 10k steps
- Policy entropy
- Q1 and Q2 losses
- Actor, Q1, and Q2 effective ranks
- Dormant fractions
- Weight norms

This is a targeted hypothesis test, not a confirmed fix. If performance improves, repeat the configuration across additional seeds before treating the change as beneficial.

### 10. Reproducibility

- Run directory: `results/CartPole-v1_sac_discrete_standard_ln_swap0.5_s1`
- Git commit: `cc58b4544c75021612ba71d8359f6d7bc4fb6c69`
- Git dirty: `false`
- Python: 3.12.16
- PyTorch: 2.15.0
- Gymnasium: 1.4.0
- NumPy: 2.5.5

## SAC Pilot 3, attempt 1: invalid (critic LR override not applied)

**Date:** 2026-12-06
**Seed:** 2
**Status:** Invalid for the critic-LR hypothesis

The terminal config check showed `critic_lr: 0.0003`, not the intended 0.0001.
The run is effectively a third baseline seed. Results directory renamed to
`results/INVALID_pilot3_critic_lr_not_applied_baseline_s2`.
Cause of the override failure: [fill in once found]

## SAC Pilot 4 — Lower Actor and Critic Learning Rates

**Status:** Completed  
**Environment:** CartPole-v1  
**Algorithm:** Discrete SAC  
**Network:** Standard MLP with LayerNorm  
**Seed:** 3  
**Training steps:** 100,000

### 1. Objective

Pilot 4 examined SAC performance with both actor and critic learning rates reduced to 0.0001.

Unlike Pilot 3, which was intended to change only the critic learning rate, Pilot 4 used a lower learning rate for both networks.

### 2. Configuration

| Parameter | Value |
|---|---:|
| Actor learning rate | 0.0001 |
| Critic learning rate | 0.0001 |
| Alpha | 0.2 |
| Batch size | 256 |
| Buffer size | 100,000 |
| Learning starts | 1,000 |
| Gamma | 0.99 |
| Tau | 0.005 |
| Updates per step | 1 |
| Parallel environments | 8 |
| Tasks | 1 |
| Seed | 3 |
| Augmentation | Disabled |
| Layer normalization | Enabled |

### 3. Evaluation results

| Steps | Mean return |
|---:|---:|
| 0 | 44.2 |
| 10,000 | 118.0 |
| 20,000 | 275.2 |
| 30,000 | 280.4 |
| 40,000 | 239.6 |
| 50,000 | 223.2 |
| 60,000 | 230.6 |
| 70,000 | 244.6 |
| 80,000 | 257.0 |
| 90,000 | 269.2 |
| 100,000 | 230.8 |

Peak observed return: **280.4 at 30,000 steps**.

Final return: **230.8**.

The agent learned quickly, reaching a mean return above 275 by 20k steps. Performance then declined, partially recovered, and declined again at the final evaluation.

### 4. Training metrics

At 100k steps:

- Entropy: 0.357 nats
- Actor loss: -42.240
- Q1 loss: 0.356
- Q2 loss: 0.280
- Alpha: 0.2
- Replay buffer size: 100,000

Entropy during the final 20k steps was approximately 0.34–0.38 nats. This suggests the policy retained stochasticity, although entropy was somewhat lower than in Pilot 3.

A critic-loss spike occurred at 86k:
- Q1 loss: 1.497
- Q2 loss: 1.257

Both losses subsequently decreased. There was no sustained critic-loss divergence in the inspected records.

### 5. Representation diagnostics

At 100k steps:

| Network | Effective rank | Stable rank | Dormant fraction | Weight norm |
|---|---:|---:|---:|---:|
| Actor | 14.103 | 52 | 0.0625 | 14.713 |
| Q1 | 8.773 | 45 | 0.0859 | 17.453 |
| Q2 | 8.372 | 43 | 0.1328 | 17.319 |

The actor maintained a substantially higher effective rank than the critics.

Q2 exhibited the highest dormant fraction, at approximately 13.3%. However, dormancy was not widespread across the networks.

### 6. Comparison with previous pilots

| Pilot | Seed | Final return | Peak observed return |
|---|---:|---:|---:|
| Pilot 1 | 0 | 144.4 | 167.6 |
| Pilot 2 | 1 | 172.0 | 422.2 |
| Pilot 3 | 2 | 225.2 | 281.0 |
| Pilot 4 | 3 | 230.8 | 280.4 |

Pilot 4 produced the highest final return among the four pilots, although its improvement over Pilot 3 was small.

Because the runs used different seeds and Pilot 4 changed both learning rates, the comparison cannot establish the independent effect of either learning rate.

### 7. Interpretation

Pilot 4 confirms that SAC can learn useful CartPole behavior under the tested configuration. However, evaluation performance remained variable and did not reliably reach the target return of approximately 475.

The training metrics did not show sustained entropy collapse or critic-loss divergence. The actor retained a higher effective rank than the critics, a pattern also observed in earlier pilots.

The results suggest that the instability in evaluation performance cannot be explained by a simple entropy-collapse or critic-loss-divergence hypothesis based on the available measurements.

### 8. Conclusion

The four pilot runs establish a preliminary SAC baseline and identify useful metrics for the main research experiment.

The pilot phase is concluded. No further implementation changes are planned before the main experiment.

### 9. Result directory

`results/CartPole-v1_sac_discrete_standard_ln_swap0.5_s3`

Files inspected:
- `eval.jsonl`
- `train.jsonl`
- `diagnostics.jsonl`
- `config.yaml`



