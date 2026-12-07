"""
Equivariance check on trained networks. 

For every end-of-task checkpoint of every clean run, measures how far the Q-network
is from respecting the reflection symmetry on the probe's reference states: 

    rel_error = ||Q(Rs) - P Q(s)|| / ||Q(s)|| (Frobenius norms over all states) 
    action_agree = fraction of states where argmax Q(Rs) = P(argmax Q(s))
        States wheres both actions tie have no greedy action to mirror and count as agreeing.

The equivariant network is equivariant by construction for any weights, so its
rel_error must stay at float32 rounding (< 1e-5) after training; anything larger
is a bug. Standard and augmented networks show how close training alone gets. 

Run from repo root: 
    python -m scripts.check_equivariance --root results/pqn_main 

Writes <root>/equivariance.csv (one row per run and checkpoint).
"""

import argparse
import glob
import os
import re

import pandas as pd
import torch 

import scripts.analyze_main as am 
from src.algorithms import make_algorithm
from src.analysis.load import find_runs, read_run_config
from src.config import load_config
from src.envs import SYMMETRIES
from src.runner import collect_reference_states
from scripts.trainability_probe import PROBE_STATES, probe_network

TOLERANCE = 1e-5    # float32 rounding; the equivariant network must stay below this

@torch.no_grad()
def equivariance_error(net: torch.nn.Module, sym, S: torch.Tensor) -> tuple[float, float]: 
    """
    Relative equivariance error and greedy-action agreement of one network. 

    Args: 
        net (torch.nn.Module): Q-network, outputs [n_states, n_actions].
        sym (Symmetry): the environment's reflection symmetry.
        S (torch.Tensor): reference states, shape [n_states, obs_dim].

    Returns: 
        tuple: (rel_error, action_agree).
    """
    perm = list(sym.action_perm)
    Q = net(S) 
    Q_R = net(sym.reflect_obs(S))

    # Equivariance means Q(Rs) equals Q(s) with its action columns permuted
    rel_error = (torch.linalg.norm(Q_R - Q[:, perm]) / torch.linalg.norm(Q)).item()

    # Greedy action in the mirrored state vs. the mirror of the greedy action 
    mirrored = torch.as_tensor(perm)[Q.argmax(1)]

    # A tie between actions has no greedy action to mirror (argmax just picks 0); count
    # it as agreeing
    tie = (Q == Q.max(1, keepdim=True).values).sum(1) > 1
    action_agree = ((Q_R.argmax(1) == mirrored) | tie).float().mean().item()

    return rel_error, action_agree

def check_run(run_dir: str) -> pd.DataFrame: 
    """
    Equivariance error at every checkpoint of one run.

    Args: 
        run_dir (str): a finished run's log folder.

    Returns: 
        pd.DataFrame: one row per checkpoint (task_id, rel_error, action_agree, run labels).
    """
    cfg = load_config(os.path.join(run_dir, "config.yaml"))
    sym = SYMMETRIES[cfg.env_id]
    S = torch.as_tensor(collect_reference_states(cfg, PROBE_STATES), dtype=torch.float32) 

    # Network of the run's own kind; each checkpoint's weights are loaded into it
    name = probe_network(cfg)
    net = make_algorithm(cfg, sym, cfg.seed).networks()[name]

    rows = []
    for path in sorted(glob.glob(os.path.join(run_dir, "ckpt_task*.pt"))):
        net.load_state_dict(torch.load(path)[name])
        err, agree = equivariance_error(net, sym, S) 
        rows.append({"task_id": int(re.search(r"ckpt_task(\d+)\.pt$", path).group(1)), 
                     "rel_error": err, "action_agree": agree})

    return pd.DataFrame(rows).assign(**read_run_config(run_dir))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/pqn_main")
    p.add_argument("--algo", default="pqn", choices=["pqn", "sac_discrete", "ppo"])
    a = p.parse_args()

    torch.set_num_threads(1) 
    finished, _ = find_runs(a.root)
    runs = [os.path.normpath(r) for r in finished
            if not am.is_dirty(r) and read_run_config(r).get("algo") == a.algo]

    df = pd.concat([check_run(r) for r in runs], ignore_index=True)
    df["condition"] = [am.condition_label(n, x) for n, x in zip(df.network, df.augment)]
    df.to_csv(os.path.join(a.root, "equivariance.csv"), index = False) 

    # Summary per condition and run kind, over all checkpoints
    pd.set_option("display.width", 160)
    summary = df.groupby(["condition", "reinit"]).agg(
        max_rel_error=("rel_error", "max"), median_rel_error = ("rel_error", "median"),
        min_action_agree=("action_agree", "min"), median_action_agree=("action_agree", "median")
    )
    print(summary.to_string(float_format=lambda x: f"{x:.3g}"))

    # The check: every equivariant checkpoint within float32 rounding
    eq = df[df.condition == "equivariant"]
    worst = eq.rel_error.max()
    print(f"\nequivariant checkpoints: {len(eq)}, worst rel_error {worst:.2e} "
          f"-> {'PASS' if worst < TOLERANCE else 'FAIL'} (tolerance {TOLERANCE:g})")

if __name__ == "__main__":
    main()