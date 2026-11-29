# Runs for each algorithm

Every algorithm runs the same experiments, so results can be compared side by side
in the paper (one panel each in the cross-algorithm figure). PQN is done; this file
lists exactly what it ran, so discrete SAC and PPO can match it.

| Algorithm | Owner | Results folders | Status |
|---|---|---|---|
| PQN | Angie McGraw | `results/pqn_main`, `results/pqn_blocks` | Done: main grid (tag `grid-pqn-v1`), blocks (`blocks-pqn-v1`), width sweep (`sweep-pqn-v1`, running) |
| Discrete SAC | Melanie Man | `results/sac_main`, `results/sac_blocks` | TODO |
| PPO | Mose Norman | `results/ppo_main`, `results/ppo_blocks` | TODO |

## 1. Shared settings (must match PQN)

Copy `experiments/configs/pqn_main.yaml` to `experiments/configs/<algo>_main.yaml`
and change only `algo` and `algo_kwargs`. Everything else stays identical:

    env_id: CartPole-v1
    n_tasks: 20
    steps_per_task: 300000
    swap_prob: 0.5
    num_envs: 8
    diag_every: 10000
    eval_episodes: 5
    layer_norm: true      # hidden 64, 2 layers (the defaults)

The task sequence is the same for every algorithm and seed (`task_seed` 0).

## 2. Main grid: 60 runs, 10 seeds

3 conditions x continual and reinit x seeds 0-9.

| Condition | `--set` options | Continual | Reinit (fresh network every task) |
|---|---|---|---|
| Standard | `network=standard` | `out_dir=$EQP_OUT/<algo>_main/continual` | add `reinit_per_task=network`, `out_dir=.../reinit` |
| Augment | `augment=true` | same | same |
| Equivariant | `network=equivariant` | same | same |

Generate the command file (replace `sac` with your algorithm's folder name and
config):

    for seed in 0 1 2 3 4 5 6 7 8 9; do
      for opt in network=standard augment=true network=equivariant; do
        echo "python run.py --config experiments/configs/sac_main.yaml --seed $seed --set out_dir=\$EQP_OUT/sac_main/continual $opt"
        echo "python run.py --config experiments/configs/sac_main.yaml --seed $seed --set out_dir=\$EQP_OUT/sac_main/reinit $opt reinit_per_task=network"
      done
    done > experiments/commands/sac_main.txt     # 60 lines

## 3. Extra blocks: 45 runs, 5 seeds (exploratory)

Seeds 0-4. Each block is a folder under `results/<algo>_blocks/`.

| Block folder | Runs | `--set` options |
|---|---|---|
| `redo` | 5 continual | `network=standard intervention=redo intervention_every=100000` |
| `equiv_redo` | 5 continual | `network=equivariant intervention=redo intervention_every=100000` |
| `ln_off` | 20: standard and equivariant, continual and reinit | `network=standard` or `network=equivariant`, plus `layer_norm=false` (reinit: add `reinit_per_task=network`) |
| `matched_compute` | 10: continual and reinit | `network=standard hidden=91` (reinit: add `reinit_per_task=network`) |
| `reinit_agent` | 5 reinit | `network=standard reinit_per_task=agent` |

Folder names must match exactly; `scripts/analyze_blocks.py` finds blocks by them.
See `experiments/commands/pqn_blocks.txt` for the full PQN list.

## 4. Width sweep (PQN only)

Hidden 32, 128, 256 x standard and equivariant x continual and reinit x seeds 0-4
(60 runs), in `results/pqn_blocks/width_<h>/`. Optional for SAC and PPO.

## 5. Before launching

1. Write what you will analyze in `docs/<algo>/analysis_plan.md` (copy the PQN one)
   and commit it before any run starts.
2. Commit the config and command file; tag the commit (e.g. `grid-sac-v1`).
3. On Explorer: `git checkout <tag>`; `git status` must be clean (an untracked file
   marks every run dirty, and dirty runs are excluded from the analysis).
4. `sbatch --array=1-60 experiments/run_grid.sh experiments/commands/sac_main.txt`

## 6. After the runs

1. Copy the results to the laptop: `results/<algo>_main/` and `results/<algo>_blocks/`.
2. Add your probed network to `PROBE_NETWORK` in `scripts/trainability_probe.py`,
   keyed by your algorithm's name in `src/algorithms/__init__.py` (e.g.
   `"sac_discrete": "critic1"`). It must output one value per action: a Q-network
   or policy logits. PPO: the policy, not the value network (one output, and
   invariant under mirroring, so it cannot fit the probe's targets).
3. Probe every run (about 5 minutes per 45 runs):

       ls -d results/sac_main/*/*/ results/sac_blocks/*/*/*/ | xargs -P 5 -n 1 python -m scripts.trainability_probe

4. Regenerate your figures and tables:

       python -m scripts.make_figures --algo sac

   This writes `paper/figures/*_sac.pdf` and `paper/tables/*_sac.tex` (PQN's files
   are never touched) and fills your panel of `fig_algorithms`.

## 7. Where it goes in the paper

`paper/main.tex`: your subsection under Algorithms (description and algorithm box),
your Results subsection, your Ablations subsection, your hyperparameter table in
Appendix A, and your line under Contributions. Search for `\teammate`.