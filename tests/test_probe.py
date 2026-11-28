"""
Tests for the trainability probe.
"""

import pandas as pd
import pytest
import torch

import scripts.trainability_probe as probe
from src.config import Config
from src.envs import SYMMETRIES
from src.runner import collect_reference_states, run 

@pytest.mark.parametrize("env_id", ["CartPole-v1", "Acrobot-v1"])
def test_targets_are_equivariant(env_id): 
    """
    Checks that the probe targets satisfy Y(Rs) = P Y(s): the reference
    batch holds each state followed by all reflections, so the second
    half of Y must equal the first half with its action columns permuted.
    """
    cfg = Config(env_id=env_id, algo="pqn", layer_norm=True) 
    sym = SYMMETRIES[env_id]
    S = torch.as_tensor(collect_reference_states(cfg, 64), dtype=torch.float32) 
    Y = probe.equivariant_targets(cfg, sym, S) 

    n = len(S) // 2
    torch.testing.assert_close(Y[n:], Y[:n][:, list(sym.action_perm)], atol=1e-5, rtol=1e-5)

@pytest.mark.parametrize("network", ["standard", "equivariant"])
def test_probe_run_writes_one_row_per_checkpoint(tmp_path, network):
    """
    Checks that probing a short 2-task run writes probe.csv with one 
    finite loss per checkpoint, and leaves the checkpoints untouched.
    """
    cfg = Config(algo="pqn", network=network, layer_norm=True, n_tasks=2,
                 steps_per_task=200, diag_every=100, log_every=10_000, diag_states=16,
                 num_envs=2, out_dir=str(tmp_path))
    run_dir = run(cfg)
    before = torch.load(f"{run_dir}/ckpt_task01.pt")["q"]

    df = probe.probe_run(run_dir, steps=5, n_states=32) 

    assert list(df.task_id) == [0, 1]
    assert df.probe_loss.notna().all() and (df.probe_loss >= 0).all()
    assert len(pd.read_csv(f"{run_dir}/probe.csv")) == 2

    after = torch.load(f"{run_dir}/ckpt_task01.pt")["q"]
    assert all(torch.equal(before[k], after[k]) for k in before)

def test_targets_do_not_depend_on_the_run_architecture():
    """
    The probe targets must be identical for every run, including runs with a 
    different hidden size or without LayerNorm (the matched-compute and LN-off blocks).
    """
    sym = SYMMETRIES["CartPole-v1"]
    base = Config(algo="pqn", layer_norm=True, hidden=64)
    S = torch.as_tensor(collect_reference_states(base, 64), dtype=torch.float32) 
    Y = probe.equivariant_targets(base, sym, S) 

    for other in [Config(algo="pqn", layer_norm=True, hidden=91), Config(algo="pqn", layer_norm=False)]:
        torch.testing.assert_close(probe.equivariant_targets(other, sym, S), Y)