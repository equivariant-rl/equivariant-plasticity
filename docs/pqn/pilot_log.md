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

## Notes

- **Thu 11/26/26, `baseline_check`:**
    - **Unsolved tasks** for the reinitialized agent: 7, 10, 13, 17, and 18, with final returns 377-475. The continual agent ends every task at 500, so these tasks are solvable; a from-scratch agent just doesn't learn them within 200k steps.
    - **The diagnostics degrade although returns don't.** Weight norm grows from 19.6 to 31.5 (reinit stays about 20), srank falls from 22.7 to 19.3 (reinit about 30), and the dormant fraction ends at 0.39 (reinit 0.16).