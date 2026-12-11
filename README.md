# equivariant-plasticity

**Research question:** Do symmetry-aware (equivariant) networks resist plasticity loss
better than standard networks in continual reinforcement learning?

CS 5180 Reinforcement Learning project: Angie McGraw, Melanie Man, Mose Norman.

- **Tasks:** agents learn a sequence of 20 CartPole tasks. Each task changes the
  physics and may flip the meaning of the two actions.
- **Networks:** three, with the same hyperparameters:
  - **Standard:** a plain MLP.
  - **Augment:** the same MLP, trained with mirrored data.
  - **Equivariant:** exactly equivariant by symmetrization, Q(s) = 1/2 [f(s) + P f(gs)].
- **Measuring plasticity:** a trainability probe measures how well a network can
  still fit a new target after training on the sequence, compared with a fresh
  network.

**Paper:** [paper/main.pdf](paper/main.pdf), tag `v1.1-paper`. In all three algorithms the
standard network loses plasticity on the probe. Equivariance speeds learning in all three,
but it does not reliably protect against plasticity loss: no detectable effect in PQN, more
loss in SAC, less in PPO.

## Algorithms

| File | Algorithm | Type | Owner |
|---|---|---|---|
| `src/algorithms/pqn.py` | PQN | Off-policy value-based (no replay, no target network) | Angie McGraw |
| `src/algorithms/sac_discrete.py` | Discrete SAC | Off-policy actor-critic | Melanie Man |
| `src/algorithms/ppo.py` | PPO | On-policy policy gradient | Mose Norman |

See [docs/RUNS.md](docs/RUNS.md) for the runs each algorithm needs: shared settings,
the main grid, the extra blocks, and how to probe and plot the results.

## Repository layout

```
equivariant-plasticity/
├── run.py                  # runs one experiment from a config
├── src/
│   ├── algorithms/         # PQN, discrete SAC, PPO (shared base class in base.py)
│   ├── networks/           # standard MLP and symmetrized equivariant network
│   ├── envs/               # CartPole task sequence, action flips, mirror symmetry
│   ├── diagnostics/        # srank, dormant neurons, weight norm
│   ├── analysis/           # loading logs, recovery time
│   ├── runner.py           # training loop shared by every algorithm
│   ├── interventions.py    # ReDo
│   └── config.py           # experiment settings
├── experiments/
│   ├── configs/            # one YAML per experiment
│   ├── commands/           # one command per run, for Slurm arrays
│   └── run_grid.sh         # Slurm array script
├── scripts/                # trainability probe, analyses, figures, tables
├── paper/                  # main.tex (AAAI 2026), figures/, tables/ (generated)
├── docs/                   # RUNS.md; per-algorithm analysis plans, pilot and run logs
├── tests/                  # pytest suite
├── results/                # run logs and checkpoints (not tracked by Git)
└── environment.yml
```

## Setup

```bash
conda env create -f environment.yml
conda activate equivariant-plasticity
python -m pytest -q          # the test suite should pass
```

After adding a new package, update `environment.yml` and run:

```bash
conda env update -f environment.yml --prune
```

## Running an experiment

One run (any config field can be overridden with `--set key=value`):

```bash
python run.py --config experiments/configs/pqn_main.yaml --seed 0 --set network=equivariant
```

A whole grid on a Slurm cluster, one array task per line of a command file:

```bash
sbatch --array=1-60 experiments/run_grid.sh experiments/commands/pqn_main.txt
```

Each run writes its logs, checkpoints, and `provenance.yaml` (git commit, dirty flag,
host, Slurm job) to its own folder under `results/`. Runs started from a working tree
with uncommitted or untracked files are marked dirty and excluded from the analysis.

## Reproducing our study

The paper (tag `v1.1-paper`) uses the runs below. Download each archive and unpack it so
the run folders sit under `results/`.

| Algorithm | Run folders | Archive |
|---|---|---|
| PQN | `pqn_main/`, `pqn_blocks/` (tags `grid-pqn-v1`, `blocks-pqn-v1`, `sweep-pqn-v1`) | `pqn-raw-logs-v1.0-paper.tar.gz` from the `v1.0-paper` release; unpack at the repo root |
| Discrete SAC | `sac_main/`, `sac_blocks/` (tag `grid-sac-v4`, 100k steps per task) | not published as an archive |
| PPO | `ppo_main/`, `ppo_blocks/` (tag `grid-ppo-v1`) | `ppo-raw-logs-grid-ppo-v1.tar.gz` from the `grid-ppo-v1` release; unpack into `results/` |

```bash
python -m scripts.make_figures --algo pqn   # add --probe to re-probe every run first (slow)
python -m scripts.make_figures --algo sac
python -m scripts.make_figures --algo ppo
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`make_figures` writes every figure to `paper/figures/` and every table to `paper/tables/`.
The fixed bootstrap seed makes reruns reproduce every table exactly. To rerun the SAC grid
itself, check out `grid-sac-v4`: the current `sac_main.yaml` is set to 300k steps per task.

Analysis plans, pilot logs and run logs are in `docs/pqn/`, `docs/sac/` and `docs/ppo/`.

## License

MIT (see `LICENSE`).