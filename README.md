# equivariant-plasticity

**Research question:** Do symmetry-aware (equivariant) networks resist plasticity loss better than standard networks in continual reinforcement learning?

CS 5180 Reinforcement Learning project - Angie McGraw, Melanie Man, Mose Norman.

## Algorithms 

| File | Algorithm | Type | Owner | 
|---|---|---|---|
| `src/algorithms/ppo.py` | PPO | On-policy policy gradient | Mose Norman | 
| `src/algorithms/pqn.py` | PQN | Off-policy value-based (no target network) | Angie McGraw |
| `src/algorithms/sac_discrete.py` | Discrete SAC | Off-policy actor-critic | Melanie Man |

## Project structure
```
equivariant-plasticity/
├── src/ 
│ ├── algorithms/           # PPO, PQN, discrete SAC 
│ ├── networks/             # standard and equivariant networks 
│ ├── envs/                 # symmetric tasks and task shifts 
│ └── diagnostics/          # dormant neurons, weight norms, representation rank 
├── experiments/ 
│ └── configs/              # settings for each experiment run 
├── results/                # logs and figures (not tracked by Git)
├── notebooks/              # analysis and plotting 
├── environment.yml 
└── README.md
```

## Setup

```bash
conda env create -f environment.yml
conda activate equivariant-plasticity
```

After adding a new package, update `environment.yml` and run: 
```bash
conda env update -f environment.yml --prune
```
