"""
Tests for PQN. They check the λ-return targets against hand-computed values, the timing
of updates, the exploration schedule, the mirror-consistency of an equivariant Q-network,
and full runs through the shared runner.
"""
import json

import numpy as np
import pytest
import torch

from src.algorithms.pqn import PQN, lambda_returns
from src.config import Config
from src.envs import SYMMETRIES
from src.runner import run

def _col(x): 
    """
    Converts a list of numbers into a float tensor with one environment column. 
    This is the [T, I] layout that lambda_returns expects, with I = 1.

    Args: 
        x (list): One number per time step.

    Returns: 
        torch.Tensor: Shape [T, 1], float32.
    """
    return torch.tensor(x, dtype=torch.float32).unsqueeze(1)

def _flags(x): 
    """
    Converts a list of 0/1 flags into a boolean tensor with one environment column, 
    matching the shape of the terminated and truncated inputs of lambda_returns.

    Args: 
        x (list): One 0/1 value per time step.

    Returns: 
        torch.Tensor: Shape [T, 1], bool.
    """
    return torch.tensor(x, dtype=torch.bool).unsqueeze(1)

def test_lambda_returns_plain_rollout():
    """
    Checks the λ-return recursion with γ = λ = 0.5, r = 1 at every step, 
    and no episode ends. 

    Worked out backward: 
    R2 = 1 + 0.5*30 = 16
    R1 = 1 + 0.5(0.5*16 + 0.5*20) = 10
    R0 = 1 + 0.5(0.5*10 + 0.5*10) = 6

    Args: 
        None

    Returns: 
        None
    """
    # lambda_returns(r, q_max, terminated, truncated, gamma, lam), one environment, three steps: 
    #      r        = rewards r_t at each step                                 -> 1, 1, 1
    #      q_max    = bootstrap values max_a' Q(s_{t+1}, a') at each step      -> 10, 20, 30
    # terminated    = True where the episode truly eneded
    # truncated     = True where the episode was cut short
    # gama, lam     = discount γ and λ (0.5 each keeps the hand calculation easy)
    R = lambda_returns(_col([1, 1, 1]), _col([10, 20, 30]), _flags([0, 0, 0]), _flags([0, 0, 0]), 0.5, 0.5)

    # Expected targets from the hand calculation above
    assert torch.allclose(R.squeeze(1), torch.tensor([6.0, 10.0, 16.0]))

def test_lambda_returns_termination_cuts_recursion():
    """
    Chceks that a terminal step has R = r and that earlier steps mix with it. 
    With the episode ending at step 1: R1 = 1, R0 = 1 + 0.5*(0.5*1 + 0.5*10) = 3.75, 
    and step 2 is unaffected (16).

    Args: 
        None

    Returns: 
        None
    """
    # terminated flag at step 1 only
    R = lambda_returns(_col([1, 1, 1]), _col([10, 20, 30]), _flags([0, 1, 0]), _flags([0, 0, 0]), 0.5, 0.5)
    assert torch.allclose(R.squeeze(1), torch.tensor([3.75, 1.0, 16.0]))

def test_lambda_returns_truncation_bootstraps():
    """
    Checks that a truncated step bootstraps from max Q(next state) without mising
    in the next return. With truncation at step 1: 
    R1 = 1 + 0.5*20 = 11, 
    R0 = 1 + 0.5*(0.5*11 + 0.5*10) = 6.25

    Args: 
        None

    Returns: 
        None
    """
    # truncated (not terminated) flag at step 1 only 
    R = lambda_returns(_col([1, 1, 1]), _col([10, 20, 30]), _flags([0, 0, 0]), _flags([0, 1, 0]), 0.5, 0.5)
    assert torch.allclose(R.squeeze(1), torch.tensor([6.25, 11.0, 16.0]))

def _cfg(**kw):
    """
    Builds a small PQN config for tests: 4 parallel environments, a 4-step rollout, LayerNorm on, 
    and a fast epsilon decay. 
    
    Any field can be overridden.

    Args: 
        **kw: Config fields that replace the defaults.

    Returns: 
        Config: the test configuration.
    """
    base = dict(algo="pqn", layer_norm=True, num_envs=4,
                algo_kwargs={"rollout_len": 4, "minibatches": 2, "eps_decay_steps": 100})
    
    base.update(kw) 

    return Config(**base)


def test_update_runs_only_when_rollout_is_full():
    """
    Feeds fake transitions to PQN and checks that update() returns {} until rollout_len steps
    are stored, then returns finite training metrics once, then {} again because the buffer
    was emptied.

    Args: 
        None

    Returns: 
        None
    """
    algo = PQN(_cfg(), SYMMETRIES["CartPole-v1"], 0)
    rng = np.random.default_rng(0) 

    def push_step():
        """
        Stores one fake environment step for all 4 environments, as the runner would.

        Args: 
            None

        Returns: 
            None
        """
        algo.observe(dict(obs=rng.standard_normal((4, 4)).astype(np.float32),
                          action=rng.integers(2, size = 4),
                          reward = np.ones(4, dtype=np.float32),
                          terminated = np.zeros(4, dtype=bool),
                          truncated = np.zeros(4, dtype=bool),
                          next_obs = rng.standard_normal((4, 4)).astype(np.float32)))

    # The first three steps must not trigger a training phase
    for _ in range(3):
        push_step()
        assert algo.update() == {}

    # The fourth step completes the rollout, so training runs and reports metrics 
    push_step() 
    metrics = algo.update()
    assert np.isfinite(metrics["loss"]) and np.isfinite(metrics["q_mean"])

    # The rollout was discarded after training (no replay buffer)
    assert algo.update() == {}

def test_epsilon_decays_linearly_then_holds():
    """
    Checks the exploration schedule: epsilon equals eps_start at step 0, falls
    linearly to eps_end over eps_decay_steps (100 here), and then stays at eps_end.

    Args: 
        None

    Returns: 
        None
    """
    algo = PQN(_cfg(), SYMMETRIES["CartPole-v1"], seed = 0)

    # Set up the step counter directly instead of simulating environment steps
    algo.env_steps = 0
    assert algo.epsilon() == pytest.approx(1.0) 
    algo.env_steps = 50                                 # halfway: (1.0 + 0.05) / 2
    assert algo.epsilon() == pytest.approx(0.525) 
    algo.env_steps = 100                                # end of the decay
    assert algo.epsilon() == pytest.approx(0.05) 
    algo.env_steps = 10_000                             # long after, epsilon stays at the floor
    assert algo.epsilon() == pytest.approx(0.05) 

def test_equivariant_pqn_picks_mirrored_actions():
    """
    Checks that with an equivariant Q-network, the greedy action for a mirrored 
    observation is the mirror of the greedy action for the original observation. 

    Args: 
        None

    Returns: 
        None
    """
    sym = SYMMETRIES["CartPole-v1"]
    algo = PQN(_cfg(network="equivariant"), sym, 0)
    obs = np.random.default_rng(1).standard_normal((64, 4)).astype(np.float32)

    # Greedy actions for the original and the mirrored observations
    a = algo.choose_action(obs, deterministic = True) 
    a_mirror = algo.choose_action(sym.reflect_obs(obs), deterministic = True)

    assert np.array_equal(a_mirror, sym.reflect_action(a))

def test_unknown_hyperparameter_is_rejected():
    """
    Checks that a misspelled algo_kwargs key raises an error instead of 
    silently falling back to a default value. 

    Args: 
        None

    Returns: 
        None
    """
    # "lrr" is a typo for "lr"
    with pytest.raises(ValueError):
        PQN(_cfg(algo_kwargs={"lrr": 1e-3}), SYMMETRIES["CartPole-v1"], 0)

@pytest.mark.parametrize("network,augment", [("standard", False), ("equivariant", False), ("standard", True)])
def test_pqn_runs_end_to_end(tmp_path, network, augment):
    """
    Runs PQN through the shared runner for two short tasks and checks that training 
    metrics were logged and are finite. 

    It covers the standard network, the equivariant network, and the standard
    network with reflection augmentation. 

    Args: 
        tmp_path: pytest-provided temporary directory for the run's logs.
        network (str): "standard" or "equivariant".
        augment (bool): whether reflection augmentation is on.

    Returns: 
        None
    """
    # 640 steps per task with 8 envs: divisible by num_envs and by diag_every, as 
    # validate() requires
    cfg = Config(algo="pqn", network = network, augment = augment, layer_norm = True, 
                 n_tasks = 2, steps_per_task = 640, diag_every = 320, log_every = 320, diag_states = 32, 
                 num_envs = 8, out_dir = str(tmp_path), algo_kwargs={"rollout_len": 8, "eps_decay_steps": 200})

    run_dir = run(cfg) 

    # train.jsonl only exists.  iupdate() returned metrics at least once
    with open(f"{run_dir}/train.jsonl") as f: 
        records = [json.loads(line) for line in f]

    assert records and all(np.isfinite(r["loss"]) for r in records)

def test_reinit_learner_keeps_schedule_and_replaces_network():
    """
    Checks that reinit_learner gives PQN new weights and a new, empty optimizer, 
    while keeping env_steps (so epsilon is unchanged) and clearing the rollout
    buffer.

    Args: 
        None

    Returns: 
        None
    """
    # Build a small PQN agent and pust it partway through its epsilon schedule
    cfg = Config(algo="pqn", layer_norm=True, num_envs=2)
    algo = PQN(cfg, SYMMETRIES[cfg.env_id], seed = 0)
    algo.env_steps = 10_000
    algo.buffer = [{"dummy": 0}]
    eps_before = algo.epsilon()
    old_q, old_opt = algo.q, algo.opt
    old_w = next(old_q.parameters()).detach().clone()

    algo.reinit_learner(seed=1000) 

    # Exploration schedule untourched
    assert algo.env_steps == 10_000
    assert algo.epsilon() == eps_before

    # New network and optimizer objects, new weights, optimizer bound to the 
    # new network 
    assert algo.q is not old_q and algo.opt is not old_opt
    assert not torch.equal(next(algo.q.parameters()), old_w) 
    assert algo.opt.param_groups[0]["params"][0] is next(algo.q.parameters())
    assert len(algo.opt.state) == 0

    # The accessors used by ReDo and diagnostics see the new objects
    assert algo.networks()["q"] is algo.q
    assert algo.optimizers() == [algo.opt]

    # No old-task transitions carried over
    assert algo.buffer == []