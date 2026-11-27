# Pilot log

Pilot runs used to choose the testbed (task sequence, `steps_per_task`, levers). These are
not reported as results. Testbed choices are made from **standard-network runs only**;
equivariant results aren't looked at here. Every lever tried is logged, including those
that failed. 

Columns: PQN, CartPole, 20 tasks x 200k steps, 3 seeds unless noted. Gap = 1 - AUC(continual) / AUC(reinit),
so negative means positive transfer. "Ceiling" = share of task switches where the continual agent's first
eval is already >= 475. Weight norm and srank are at the end of task 19, continual / reinit. 

| Date | Commit | Run set | Lever | Stationary | Solvable (reinit) | Gap tasks 1-9 -> 10-19 | Gap slope | Ceiling | Weight norm | srank | Verdict | 
|---|---|---|---|---|---|---|---|---|---|---|---|
| Thu 11/26 | f5b3d74 | `baseline_check` | none (LayerNorm on, hidden 64, epochs 2) | 500 / 500 / 500 | 15/20 | -0.50 -> -0.61 | -0.013 to -0.016 | 74% | 31.5 / 20.1 | 19.3 / 30.7 | No plasticity loss in returns; tasks too similar |
| Thu 11/26 | e59c952 | `levers/ln_off` | LayerNorm off | not run | 13/20 | -0.84 -> -0.77 | -0.004 to +0.003 | 60% | 34.7 / 21.7 | 9.3 / 13.3 | No plasticity loss; tasks too similar | 
| Thu 11/26 | e59c952 | `levers/hidden32` | hidden 32 | not run | 13/20 | -0.83 -> -0.75 | +0.001 to +0.005 | 70% | 24.1 / 16.3 | 14.0 / 14.3 | Passes the pilot rule, but the drift is negligible, not counted | 
| Thu 11/26 | e59c952 | `levers/epochs4` | epochs 4 | not run | 17/20 | -0.18 -> -0.17 | -0.003 to -0.002 | 72% | 33.5 / 20.5 | 16.0 / 34.0 | No plasticity loss; best reference; chosen as base for the swap runs |
| Thu 11/26 | a3ef57b | `levers/long300k` | epochs 4, 300k steps per task | not run | 15/20 | -0.12 -> -0.10 | +0.000 to +0.001 | 77% | | | Passes the pilot rule, but the drift is negligible; not counted | 
| Thu 11/26 | a3ef57b | `levers/swap05` | epochs 4, 300k, swap_prob 0.5 | not run | 17/20 | -0.13 -> -0.11 | -0.000 to +0.001 | 84% | | | No plasticity loss; flips break the policy (return 12) but it recovers in a median of 12.9k steps vs 46k for reinit |

## Notes

- **Thu 11/26/26, `baseline_check`:**
    - **Unsolved tasks** for the reinitialized agent: 7, 10, 13, 17, and 18, with final returns 377-475. The continual agent ends every task at 500, so these tasks are solvable; a from-scratch agent just doesn't learn them within 200k steps.
    - **The diagnostics degrade although returns don't.** Weight norm grows from 19.6 to 31.5 (reinit stays about 20), srank falls from 22.7 to 19.3 (reinit about 30), and the dormant fraction ends at 0.39 (reinit 0.16).
- **Thu 11/26/26, `levers`:**
    - The network levers don't move the ceiling (60-74%). The bottleneck is how similar the tasks are, so next we test the action-label swap.