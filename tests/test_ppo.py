"""
Tests for PPO: GAE against hand-computed values, update timing, mirror-consistency of
the equivariant actor and critic, the augmentation path, reinit, and full runs through
the shared runner.
"""
import json

import numpy as np
import pytest
import torch

from src.algorithms.ppo import PPO, gae
from src.config import Config
from src.envs import SYMMETRIES
from src.runner import run


def _col(x):
    """Float tensor of shape [T, 1] (one environment)."""
    return torch.tensor(x, dtype=torch.float32).unsqueeze(1)


def _flags(x):
    """Bool tensor of shape [T, 1] (one environment)."""
    return torch.tensor(x, dtype=torch.bool).unsqueeze(1)


def test_gae_plain_rollout():
    """
    gamma = lambda = 0.5, r = 1, V(s_t) = 0, V(s_{t+1}) = 2 at every step, no episode ends.
    delta = 1 + 0.5*2 = 2 at every step.
    A2 = 2; A1 = 2 + 0.25*2 = 2.5; A0 = 2 + 0.25*2.5 = 2.625
    """
    A = gae(_col([1, 1, 1]), _col([0, 0, 0]), _col([2, 2, 2]), _flags([0, 0, 0]), _flags([0, 0, 0]), 0.5, 0.5)
    assert torch.allclose(A.squeeze(1), torch.tensor([2.625, 2.5, 2.0]))


def test_gae_termination_cuts_bootstrap_and_recursion():
    """
    Termination at step 1: delta1 = r = 1 (no bootstrap) and A1 = 1; A0 = 2 + 0.25*1 = 2.25;
    step 2 is unaffected.
    """
    A = gae(_col([1, 1, 1]), _col([0, 0, 0]), _col([2, 2, 2]), _flags([0, 1, 0]), _flags([0, 0, 0]), 0.5, 0.5)
    assert torch.allclose(A.squeeze(1), torch.tensor([2.25, 1.0, 2.0]))


def test_gae_truncation_bootstraps_but_cuts_recursion():
    """
    Truncation at step 1: delta1 = 2 still bootstraps from V(next) but A1 = delta1 = 2 does not
    include A2; A0 = 2 + 0.25*2 = 2.5; step 2 is unaffected.
    """
    A = gae(_col([1, 1, 1]), _col([0, 0, 0]), _col([2, 2, 2]), _flags([0, 0, 0]), _flags([0, 1, 0]), 0.5, 0.5)
    assert torch.allclose(A.squeeze(1), torch.tensor([2.5, 2.0, 2.0]))


def _cfg(**kw):
    """Small PPO config for tests: 4 envs and a 4-step rollout, LayerNorm on."""
    base = dict(algo="ppo", layer_norm=True, num_envs=4,
                algo_kwargs={"rollout_len": 4, "minibatches": 2})
    base.update(kw)
    return Config(**base)


def _push_step(algo, rng):
    algo.observe(dict(obs=rng.standard_normal((4, 4)).astype(np.float32),
                      action=rng.integers(2, size=4),
                      reward=np.ones(4, dtype=np.float32),
                      terminated=np.zeros(4, dtype=bool),
                      truncated=np.zeros(4, dtype=bool),
                      next_obs=rng.standard_normal((4, 4)).astype(np.float32)))


@pytest.mark.parametrize("augment", [False, True])
def test_update_runs_only_when_rollout_is_full(augment):
    """update() returns {} until rollout_len steps are stored, then finite metrics once, then {}."""
    algo = PPO(_cfg(augment=augment), SYMMETRIES["CartPole-v1"], 0)
    rng = np.random.default_rng(0)

    for _ in range(3):
        _push_step(algo, rng)
        assert algo.update() == {}

    _push_step(algo, rng)
    metrics = algo.update()
    assert metrics and all(np.isfinite(v) for v in metrics.values())
    assert algo.update() == {}                          # on-policy: the rollout was discarded


def test_first_minibatch_ratio_is_one():
    """Old log-probs come from the current policy, so before any step approx_kl is 0 (single minibatch, 1 epoch)."""
    algo = PPO(_cfg(algo_kwargs={"rollout_len": 4, "minibatches": 1, "epochs": 1}),
               SYMMETRIES["CartPole-v1"], 0)
    rng = np.random.default_rng(0)
    for _ in range(4):
        _push_step(algo, rng)
    metrics = algo.update()
    assert abs(metrics["approx_kl"]) < 1e-6 and metrics["clip_frac"] == 0.0


def test_equivariant_actor_mirrors_and_critic_is_invariant():
    """Greedy action of a mirrored observation is the mirrored action; V is unchanged by mirroring."""
    sym = SYMMETRIES["CartPole-v1"]
    algo = PPO(_cfg(network="equivariant"), sym, 0)
    obs = np.random.default_rng(1).standard_normal((64, 4)).astype(np.float32)

    a = algo.choose_action(obs, deterministic=True)
    a_mirror = algo.choose_action(sym.reflect_obs(obs), deterministic=True)
    assert np.array_equal(a_mirror, sym.reflect_action(a))

    x = torch.as_tensor(obs)
    with torch.no_grad():
        assert torch.allclose(algo.critic(x), algo.critic(sym.reflect_obs(x)), atol=1e-5)


def test_sampling_is_reproducible_and_valid():
    """Same seed gives the same sampled actions; actions are valid indices."""
    sym = SYMMETRIES["CartPole-v1"]
    obs = np.random.default_rng(2).standard_normal((32, 4)).astype(np.float32)
    a1 = PPO(_cfg(), sym, 3).choose_action(obs)
    a2 = PPO(_cfg(), sym, 3).choose_action(obs)
    assert np.array_equal(a1, a2) and set(a1) <= {0, 1}


def test_unknown_hyperparameter_is_rejected():
    with pytest.raises(ValueError):
        PPO(_cfg(algo_kwargs={"lrr": 1e-3}), SYMMETRIES["CartPole-v1"], 0)


def test_networks_and_optimizers_cover_everything_trained():
    """Diagnostics and ReDo must see actor and critic, and the optimizer must own all their parameters."""
    algo = PPO(_cfg(), SYMMETRIES["CartPole-v1"], 0)
    assert set(algo.networks()) == {"actor", "critic"}
    owned = {id(p) for g in algo.opt.param_groups for p in g["params"]}
    for net in algo.networks().values():
        assert all(id(p) in owned for p in net.parameters())
    assert algo.optimizers() == [algo.opt]


@pytest.mark.parametrize("network,augment", [("standard", False), ("equivariant", False), ("standard", True)])
def test_ppo_runs_end_to_end(tmp_path, network, augment):
    """Two short tasks through the shared runner; training metrics are logged and finite."""
    cfg = Config(algo="ppo", network=network, augment=augment, layer_norm=True,
                 n_tasks=2, steps_per_task=640, diag_every=320, log_every=320, diag_states=32,
                 num_envs=8, out_dir=str(tmp_path), algo_kwargs={"rollout_len": 8})

    run_dir = run(cfg)

    with open(f"{run_dir}/train.jsonl") as f:
        records = [json.loads(line) for line in f]
    assert records and all(np.isfinite(r["policy_loss"]) for r in records)


def test_reinit_learner_replaces_networks_and_clears_rollout():
    cfg = Config(algo="ppo", layer_norm=True, num_envs=2)
    algo = PPO(cfg, SYMMETRIES[cfg.env_id], seed=0)
    algo.buffer = [{"dummy": 0}]
    old_actor, old_critic, old_opt = algo.actor, algo.critic, algo.opt
    old_w = next(old_actor.parameters()).detach().clone()

    algo.reinit_learner(seed=1000)

    assert algo.actor is not old_actor and algo.critic is not old_critic and algo.opt is not old_opt
    assert not torch.equal(next(algo.actor.parameters()), old_w)
    assert len(algo.opt.state) == 0
    assert algo.networks()["actor"] is algo.actor and algo.optimizers() == [algo.opt]
    assert algo.buffer == []
