# SAC Pilot Log

## Experiment 001 — Initial SAC baseline

**Status:** Completed  
**Date:** December 3, 2026  
**Environment:** CartPole-v1  
**Algorithm:** Discrete Soft Actor-Critic (`sac_discrete`)  
**Seed:** 0  
**Git commit:** `4521f29ebb31f0395b4d9159f79b957107b9a85d`  
**Git dirty:** false

### 1. Objective

Establish a baseline for discrete SAC on task 0 before conducting hyperparameter tuning or comparing network architectures.

Target evaluation return: approximately 475 or higher.

### 2. Configuration

| Parameter | Value |
|---|---:|
| Network | standard |
| Layer normalization | true |
| Tasks | 1 |
| Global environment steps | 100,000 |
| Parallel environments | 8 |
| Diagnostic interval | 10,000 |
| Evaluation episodes | 5 |
| Replay buffer size | 100,000 |
| Batch size | 256 |
| Learning starts | 1,000 |
| Gamma | 0.99 |
| Tau | 0.005 |
| Alpha | 0.2 |
| Actor learning rate | 0.0003 |
| Critic learning rate | 0.0003 |
| Updates per step | 1 |

### 3. Results

| Global steps | Mean evaluation return |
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

**Best observed evaluation return:** 167.6 at 20,000 steps.

**Final evaluation return:** 144.4.

**Target achieved:** No.

### 4. Training observations

- The agent learned substantially above its initial performance.
- Performance peaked at 20,000 steps and subsequently declined.
- Performance remained relatively stable around 135–145 during the latter part of training.
- Alpha remained fixed at 0.2.
- Replay buffer reached 100,000 transitions.
- Critic losses showed occasional spikes, particularly around 54,000 and 94,000 steps.
- Actor loss became increasingly negative throughout training.

### 5. Network diagnostics

| Network | Effective rank at start | Effective rank at 100k |
|---|---:|---:|
| Actor | 7.54 | 15.02 |
| Q1 | 7.63 | 8.66 |
| Q2 | 7.34 | 8.65 |

Dormant fraction at 100k:
- Actor: 7.8%
- Q1: 13.3%
- Q2: 9.4%

The actor's effective rank increased substantially. There is no evidence of widespread network dormancy.

### 6. Interpretation

The initial SAC baseline learns a useful policy but does not reach the target return.

The decline after 20,000 steps suggests a potential optimization or learning-stability issue.

Possible factors to investigate:
- Fixed entropy coefficient (alpha).
- Actor and critic update frequency.
- Critic learning stability.
- Policy entropy over training.

No causal conclusion can be drawn from this single run.

### 7. Next steps

1. Inspect the SAC update implementation.
2. Establish the actual number of gradient updates per environment step.
3. Determine whether policy entropy can be logged.
4. Investigate critic loss behavior and, if possible, add Q-value prediction diagnostics.
5. Select one hyperparameter to vary for the next pilot.
6. Keep all other settings unchanged.
7. Compare the next pilot against this baseline.

### 8. Result files

Run directory:

`results/CartPole-v1_sac_discrete_standard_ln_swap0.5_s0/`

Files:
- `config.yaml`
- `provenance.yaml`
- `eval.jsonl`
- `train.jsonl`
- `diagnostics.jsonl`
- `episodes.jsonl`
- `tasks.yaml`
- `ckpt_task00.pt`

**Overall conclusion:** Valid, reproducible SAC baseline established. Performance below target; further tuning and diagnosis required.
