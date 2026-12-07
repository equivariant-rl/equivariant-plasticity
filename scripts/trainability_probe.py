"""
Trainability probe: how well can each saved network still learn something new? 

For every end-of-task checkpoint of a run, copy the Q-network, attach a fresh Adam optimizer,
regress onto fixed random targets on the reference states for a fixed number of steps, and 
record the final loss. Higher loss = less plasticity.

The targets are equivariant (Y(Rs) = P Y(s)), so every architecture, including the 
equivariant network, can represent them; the probe measures lost trainability, not
architectural capacity. Targets, states, and fit settings are identical for every 
run.

Run from the repo root, one or more run folders per call:
    python -m scripts.trainability_probe results/pqn_main/continual/<run>
    ls -d results/pqn_main/*/*/ | xargs -P 5 -n 1 python -m scripts.trainability_probe

Writes <run_dir>/probe.csv with one row per checkpoint.


- The targets come from a standard network for every run, so the standard and equivariant runs 
  face identical targets.
- Symmetrizing the targets is what makes the comparison fair. An equivariant network can only 
  represent equivariant functions. With unsymmetrized targets, it would look "less trainable"
  just because of its architecture.
"""
import argparse
import copy
import dataclasses
import glob
import os
import re

import pandas as pd
import torch

from src.algorithms import make_algorithm
from src.analysis.load import read_run_config
from src.config import load_config
from src.envs import SYMMETRIES
from src.runner import collect_reference_states

# Fixed in docs/pqn/analysis_plan.md: do not change after main-grid probe results are seen
PROBE_STEPS = 2000                  # Adam steps per fit
PROBE_LR = 1e-3
PROBE_BATCH = 256
PROBE_STATES = 1024                 # reference states; the batch also holds each state's reflection (2x rows) 
TARGET_SEED = 0                     # seeds the random target network (same targets for every run)
FIT_SEED = 0                        # seeds the minibatch order (same order for every fit) 
TARGET_HIDDEN = 64                  # target network architecture is fixed (the main grid's), so every run, 
                                    # including the hidden-91 and LayerNorm-off blocks, get identical targets
TARGET_LAYER_NORM = True

# The network probed (and checked for equivariance) in each algorithm, by its name in
# networks(). It must output one value per action so it can fit the equivariant
# targets: a Q-network or policy logits, not a state-value network (one output, and
# invariant rather than equivariant).
PROBE_NETWORK = {"pqn": "q",
                 "ppo": "actor",            # the policy logits, not the critic
                 "sac_discrete": "q1"}      # a Q-network, one output per action

def probe_network(cfg) -> str:
    """
    Name of the network to probe for the run's algorithm.

    Args:
        cfg (Config): the run's config.

    Returns:
        str: a key of the algorithm's networks().

    Raises:
        KeyError: if the algorithm has no entry in PROBE_NETWORK yet.
    """
    if cfg.algo not in PROBE_NETWORK:
        raise KeyError(f"no probed network for algo '{cfg.algo}': add it to PROBE_NETWORK in "
                       "scripts/trainability_probe.py (a network with one output per action)")
    return PROBE_NETWORK[cfg.algo]

def equivariant_targets(cfg, sym, S: torch.Tensor) -> torch.Tensor: 
    """
    Builds fixed random regression targets that respect the reflection symmetry.

    A randomly initialized standard network g is symmetrized, 
    Y(s) = 1/2 (g(s) + P g(Rs)), where P permutes the action outputs. Since the
    permutation is an involution, Y(Rs) = P Y(s). Each output column is then 
    standardized over the states.

    Args: 
        cfg (Config): the run's config (env and network sizes are used).
        sym (Symmetry): the environment's reflection symmetry.
        S (torch.Tensor): reference states, shape [n_states, obs_dim].

    Returns: 
        torch.Tensor: targets, shape [n_states, n_actions].
    """
    # Same architecture family for every run, so targets don't depend on the run's
    # network kind or algorithm (always a PQN standard Q-network)
    # algo_kwargs is cleared because it belongs to the run's algorithm and PQN rejects other
    # algorithms' keys; it does not affect the network weights.
    target_cfg = dataclasses.replace(cfg, algo="pqn", network="standard", augment=False,
                                     hidden=TARGET_HIDDEN, layer_norm=TARGET_LAYER_NORM,
                                     algo_kwargs={})
    g = make_algorithm(target_cfg, sym, 10_000 + TARGET_SEED).networks()["q"]

    with torch.no_grad(): 
        perm = list(sym.action_perm)
        Y = 0.5 * (g(S) + g(sym.reflect_obs(S))[:, perm])

    return (Y - Y.mean(0)) / (Y.std(0) + 1e-8)

def probe_loss(net: torch.nn.Module, S: torch.Tensor, Y: torch.Tensor, steps: int = PROBE_STEPS) -> float: 
    """
    Fits a copy of net to (S, Y) from its current weights and returns the final 
    loss. 

    Args: 
        net (torch.nn.Module): the network to probe; it is not modified. 
        S (torch.Tensor): reference states, shape [n_states, obs_dim].
        Y (torch.Tensor): targets, shape [n_states, n_actions].

    Returns: 
        float: mean squared error on all states after steps steps.
    """
    net = copy.deepcopy(net) 
    opt = torch.optim.Adam(net.parameters(), lr=PROBE_LR)
    gen = torch.Generator().manual_seed(FIT_SEED) 

    for _ in range(steps):
        idx = torch.randint(len(S), (PROBE_BATCH,), generator=gen) 
        loss = ((net(S[idx]) - Y[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        return ((net(S) - Y) ** 2).mean().item()

def probe_run(run_dir: str, steps: int = PROBE_STEPS, n_states: int = PROBE_STATES) -> pd.DataFrame: 
    """
    Probes every checkpoint of one run and writes <run_dir>/probe.csv.

    Args: 
        run_dir (str): a finished run's log folder.

    Returns: 
        pd.DataFrame: one row per checkpoint (task_id, probe_loss, plus the run's labels).
    """
    run_dir = os.path.normpath(run_dir)

    cfg = load_config(os.path.join(run_dir, "config.yaml"))
    sym = SYMMETRIES[cfg.env_id]

    S = torch.as_tensor(collect_reference_states(cfg, n_states), dtype=torch.float32)
    Y = equivariant_targets(cfg, sym, S) 

    # Network of the run's own kind; each checkpoint's weights are loaded into it
    name = probe_network(cfg)
    net = make_algorithm(cfg, sym, cfg.seed).networks()[name]

    rows = []
    for path in sorted(glob.glob(os.path.join(run_dir, "ckpt_task*.pt"))):
        task_id = int(re.search(r"ckpt_task(\d+)\.pt$", path).group(1))
        net.load_state_dict(torch.load(path)[name])
        rows.append({"task_id": task_id, "probe_loss": probe_loss(net, S, Y, steps)})

    df = pd.DataFrame(rows).assign(**read_run_config(run_dir))
    df.to_csv(os.path.join(run_dir, "probe.csv"), index=False) 

    return df

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default="pqn",
               choices=["pqn", "sac_discrete", "ppo"])
    p.add_argument("runs", nargs="+", help="run folders to probe")
    a = p.parse_args()

    torch.set_num_threads(1)
    for run_dir in a.runs: 
        df = probe_run(run_dir) 
        first, last = df.probe_loss.iloc[0], df.probe_loss.iloc[-1]
        print(f"{run_dir}: probe loss after task {df.task_id.iloc[0]} / {df.task_id.iloc[-1]} = {first:.4f} / {last:.4f}")

if __name__ == "__main__":
    main()