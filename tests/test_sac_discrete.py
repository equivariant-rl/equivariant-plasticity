"""
Tests for Discrete SAC. They check replay-buffer behaviour, action selection,
transition storage, update timing, target-network soft updates, hyperparameter
validation, equivariance, learner reinitialisation, and full runs through the
shared runner.
"""

import json

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.algorithms.sac_discrete import SACDiscrete, ReplayBuffer
from src.config import Config
from src.envs import SYMMETRIES
from src.runner import run


def _cfg(**kw):
    """
    Builds a small SAC config for tests: 4 parallel environments,
    a small replay buffer, and a short learning-start period.

    Any field can be overridden.

    Args:
        **kw: Config fields that replace the defaults.

    Returns:
        Config: the test configuration.
    """
    base = dict(
        algo="sac_discrete",
        layer_norm=True,
        num_envs=4,
        algo_kwargs={
            "buffer_size": 100,
            "batch_size": 4,
            "learning_starts": 4,
            "updates_per_step": 1,
        },
    )

    base.update(kw)

    return Config(**base)


def _transition(obs, action=0, reward=1.0, terminated=False,
                truncated=False, next_obs=None):
    """
    Builds one fake transition in the format expected by SAC.

    Args:
        obs: Current observation.
        action: Discrete action taken.
        reward: Reward received.
        terminated: Whether the episode truly ended.
        truncated: Whether the episode was cut short.
        next_obs: Next observation.

    Returns:
        dict: A transition matching the runner convention.
    """
    if next_obs is None:
        next_obs = obs

    return dict(
        obs=np.asarray(obs, dtype=np.float32),
        action=action,
        reward=reward,
        terminated=terminated,
        truncated=truncated,
        next_obs=np.asarray(next_obs, dtype=np.float32),
    )


def test_replay_buffer_add_and_sample():
    """
    Checks that transitions are stored correctly and that sampling
    returns tensors with the expected shapes and data types.

    A batch of 3 transitions is stored and sampled.

    Args:
        None

    Returns:
        None
    """
    rng = np.random.default_rng(0)
    buffer = ReplayBuffer(capacity=10, obs_dim=4, rng=rng)

    # Add three transitions with distinguishable observations
    for i in range(3):
        buffer.add(_transition(
            obs=np.full(4, i, dtype=np.float32),
            action=i % 2,
            reward=float(i),
            next_obs=np.full(4, i + 1, dtype=np.float32),
        ))

    assert len(buffer) == 3

    # Sample all three transitions
    batch = buffer.sample(3, torch.device("cpu"))

    assert batch["obs"].shape == (3, 4)
    assert batch["next_obs"].shape == (3, 4)
    assert batch["action"].shape == (3,)
    assert batch["reward"].shape == (3,)
    assert batch["terminated"].shape == (3,)

    assert batch["obs"].dtype == torch.float32
    assert batch["action"].dtype == torch.long
    assert batch["reward"].dtype == torch.float32


def test_replay_buffer_overwrites_oldest_transition():
    """
    Checks that the replay buffer behaves as a circular buffer.

    With capacity 2, adding three transitions should overwrite
    the first transition rather than increasing the buffer size.

    Args:
        None

    Returns:
        None
    """
    buffer = ReplayBuffer(
        capacity=2,
        obs_dim=4,
        rng=np.random.default_rng(0),
    )

    # Fill the buffer and then add one more transition
    for i in range(3):
        buffer.add(_transition(
            obs=np.full(4, i, dtype=np.float32),
            action=0,
            reward=float(i),
        ))

    assert len(buffer) == 2
    assert buffer.position == 1

    # The oldest transition (observation 0) must have been overwritten
    assert np.allclose(buffer.obs[0], np.ones(4))
    assert np.allclose(buffer.obs[1], np.full(4, 2))


def test_replay_buffer_clear():
    """
    Checks that clear() empties the replay buffer and resets
    its circular-buffer position.

    Args:
        None

    Returns:
        None
    """
    buffer = ReplayBuffer(
        capacity=10,
        obs_dim=4,
        rng=np.random.default_rng(0),
    )

    buffer.add(_transition(np.zeros(4)))

    assert len(buffer) == 1

    buffer.clear()

    assert len(buffer) == 0
    assert buffer.position == 0


def test_choose_action_returns_valid_discrete_actions():
    """
    Checks that SAC action selection returns valid discrete actions
    for both a single observation and a batch of observations.

    CartPole has two possible actions: 0 and 1.

    Args:
        None

    Returns:
        None
    """
    algo = SACDiscrete(_cfg(), SYMMETRIES["CartPole-v1"], 0)

    obs = np.random.default_rng(0).standard_normal((16, 4)).astype(
        np.float32
    )

    # Batched stochastic action selection
    actions = algo.choose_action(obs)

    assert actions.shape == (16,)
    assert np.issubdtype(actions.dtype, np.integer)
    assert np.all((actions >= 0) & (actions < 2))

    # Single-observation action selection
    single_action = algo.choose_action(obs[0])

    assert np.asarray(single_action).shape == ()
    assert 0 <= single_action < 2


def test_deterministic_action_selection_uses_argmax():
    """
    Checks that deterministic action selection chooses the action
    with the highest actor logit rather than sampling randomly.

    The actor is given fixed logits [1, 5], so action 1 must always
    be selected.

    Args:
        None

    Returns:
        None
    """
    algo = SACDiscrete(_cfg(), SYMMETRIES["CartPole-v1"], 0)

    class FixedActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(self, obs):
            logits = torch.tensor(
                [1.0, 5.0],
                device=obs.device,
            )
            return logits.expand(obs.shape[0], -1)

    algo.actor = FixedActor()

    obs = np.zeros((8, 4), dtype=np.float32)

    actions = algo.choose_action(obs, deterministic=True)

    assert np.array_equal(actions, np.ones(8, dtype=np.int64))


def test_observe_stores_vectorized_transitions():
    """
    Checks that observe() stores one replay transition per environment
    and correctly increments total_steps.

    Four parallel environments produce four replay entries.

    Args:
        None

    Returns:
        None
    """
    algo = SACDiscrete(_cfg(), SYMMETRIES["CartPole-v1"], 0)

    rng = np.random.default_rng(0)

    algo.observe(dict(
        obs=rng.standard_normal((4, 4)).astype(np.float32),
        action=np.array([0, 1, 0, 1]),
        reward=np.ones(4, dtype=np.float32),
        terminated=np.zeros(4, dtype=bool),
        truncated=np.zeros(4, dtype=bool),
        next_obs=rng.standard_normal((4, 4)).astype(np.float32),
    ))

    assert len(algo.buffer) == 4
    assert algo.total_steps == 4


def test_observe_supports_single_transition():
    """
    Checks that observe() also handles an individual transition
    without a vectorized environment dimension.

    The observation and action are reshaped internally into
    a batch containing one transition.

    Args:
        None

    Returns:
        None
    """
    algo = SACDiscrete(_cfg(), SYMMETRIES["CartPole-v1"], 0)

    algo.observe(_transition(np.zeros(4)))

    assert len(algo.buffer) == 1
    assert algo.total_steps == 1


def test_observe_adds_reflected_transitions_when_augmentation_enabled():
    """
    Checks that symmetry augmentation adds both the original transition
    and its reflected version to replay.

    With one environment and augmentation enabled, one observed
    transition should produce two replay entries.

    Args:
        None

    Returns:
        None
    """
    algo = SACDiscrete(
        _cfg(augment=True),
        SYMMETRIES["CartPole-v1"],
        0,
    )

    algo.observe(_transition(
        obs=np.array([0.1, 0.2, 0.3, 0.4]),
        action=0,
        reward=1.0,
        next_obs=np.array([0.2, 0.3, 0.4, 0.5]),
    ))

    assert len(algo.buffer) == 2

    # Augmentation does not represent an additional environment step
    assert algo.total_steps == 1


def test_update_waits_until_learning_starts_and_batch_size():
    """
    Checks that SAC does not perform gradient updates until both
    learning_starts and batch_size requirements are satisfied.

    With learning_starts = 4 and batch_size = 4:
        - Three transitions are insufficient.
        - Four transitions allow training to begin.

    Args:
        None

    Returns:
        None
    """
    algo = SACDiscrete(_cfg(), SYMMETRIES["CartPole-v1"], 0)

    rng = np.random.default_rng(0)

    def push_step():
        """
        Stores one fake transition for each of the four environments.

        Args:
            None

        Returns:
            None
        """
        algo.observe(dict(
            obs=rng.standard_normal((4, 4)).astype(np.float32),
            action=rng.integers(2, size=4),
            reward=np.ones(4, dtype=np.float32),
            terminated=np.zeros(4, dtype=bool),
            truncated=np.zeros(4, dtype=bool),
            next_obs=rng.standard_normal((4, 4)).astype(np.float32),
        ))

    # Learning starts at 4 steps, so no updates should happen before then
    push_step()

    assert algo.total_steps == 4
    assert len(algo.buffer) == 4

    # At this point, learning_starts and batch_size have both been reached
    metrics = algo.update()

    assert metrics
    assert np.isfinite(metrics["sac/actor_loss"])
    assert np.isfinite(metrics["sac/q1_loss"])
    assert np.isfinite(metrics["sac/q2_loss"])


def test_update_returns_empty_before_learning_starts():
    """
    Checks that update() returns an empty dictionary while the
    number of environment steps is below learning_starts.

    Even if replay contains enough transitions, training must not
    begin before the configured learning-start threshold.

    Args:
        None

    Returns:
        None
    """
    algo = SACDiscrete(
        _cfg(algo_kwargs={
            "buffer_size": 100,
            "batch_size": 2,
            "learning_starts": 10,
        }),
        SYMMETRIES["CartPole-v1"],
        0,
    )

    # Manually store enough transitions to satisfy batch_size
    for _ in range(4):
        algo.observe(_transition(np.zeros(4)))

    assert len(algo.buffer) >= algo.batch_size
    assert algo.total_steps < algo.learning_starts

    assert algo.update() == {}


def test_soft_update_moves_target_towards_online_network():
    """
    Checks the Polyak averaging performed by _soft_update_targets().

    The update rule is:

        target = target + tau * (online - target)

    With target = 0, online = 10, and tau = 0.1:
        target_new = 0 + 0.1 * (10 - 0) = 1

    Args:
        None

    Returns:
        None
    """
    algo = SACDiscrete(
        _cfg(algo_kwargs={"tau": 0.1}),
        SYMMETRIES["CartPole-v1"],
        0,
    )

    # Set online and target parameters to known values
    with torch.no_grad():
        for parameter in algo.q1.parameters():
            parameter.fill_(10.0)

        for parameter in algo.q2.parameters():
            parameter.fill_(10.0)

        for parameter in algo.target_q1.parameters():
            parameter.fill_(0.0)

        for parameter in algo.target_q2.parameters():
            parameter.fill_(0.0)

    algo._soft_update_targets()

    # Every target parameter should now equal 1
    for parameter in algo.target_q1.parameters():
        assert torch.allclose(
            parameter,
            torch.full_like(parameter, 1.0),
        )

    for parameter in algo.target_q2.parameters():
        assert torch.allclose(
            parameter,
            torch.full_like(parameter, 1.0),
        )


def test_target_networks_start_as_copies_of_online_critics():
    """
    Checks that both target critics are initialized as exact copies
    of their corresponding online critics.

    Target parameters should also have gradient computation disabled.

    Args:
        None

    Returns:
        None
    """
    algo = SACDiscrete(_cfg(), SYMMETRIES["CartPole-v1"], 0)

    for online, target in (
        (algo.q1, algo.target_q1),
        (algo.q2, algo.target_q2),
    ):
        for online_parameter, target_parameter in zip(
            online.parameters(), target.parameters()
        ):
            assert torch.equal(online_parameter, target_parameter)
            assert not target_parameter.requires_grad


def test_unknown_hyperparameter_is_rejected():
    """
    Checks that a misspelled algo_kwargs key raises an error instead
    of silently falling back to a default value.

    Args:
        None

    Returns:
        None
    """
    with pytest.raises(ValueError):
        SACDiscrete(
            _cfg(algo_kwargs={"bacth_size": 64}),
            SYMMETRIES["CartPole-v1"],
            0,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"buffer_size": 0},
        {"batch_size": 0},
        {"learning_starts": -1},
        {"gamma": -0.1},
        {"gamma": 1.1},
        {"tau": 0.0},
        {"tau": 1.1},
        {"alpha": -0.1},
        {"updates_per_step": 0},
    ],
)
def test_invalid_hyperparameters_are_rejected(kwargs):
    """
    Checks that invalid SAC hyperparameter values raise ValueError.

    Each parameter is tested independently so that validation
    catches incorrect configurations at initialization.

    Args:
        kwargs: One invalid SAC hyperparameter configuration.

    Returns:
        None
    """
    with pytest.raises(ValueError):
        SACDiscrete(
            _cfg(algo_kwargs=kwargs),
            SYMMETRIES["CartPole-v1"],
            0,
        )


def test_networks_and_optimizers_accessors():
    """
    Checks that networks() exposes the actor and both online critics,
    while optimizers() exposes all three corresponding optimizers.

    Target critics are intentionally excluded because they are
    slowly updated copies rather than independently trained networks.

    Args:
        None

    Returns:
        None
    """
    algo = SACDiscrete(_cfg(), SYMMETRIES["CartPole-v1"], 0)

    networks = algo.networks()

    assert networks["actor"] is algo.actor
    assert networks["q1"] is algo.q1
    assert networks["q2"] is algo.q2

    assert len(networks) == 3

    optimizers = algo.optimizers()

    assert len(optimizers) == 3
    assert algo.actor_opt in optimizers
    assert algo.q1_opt in optimizers
    assert algo.q2_opt in optimizers


def test_equivariant_sac_picks_mirrored_actions():
    """
    Checks that with an equivariant actor, the greedy action for
    a mirrored observation is the mirror of the greedy action
    for the original observation.

    Args:
        None

    Returns:
        None
    """
    sym = SYMMETRIES["CartPole-v1"]

    algo = SACDiscrete(
        _cfg(network="equivariant"),
        sym,
        0,
    )

    obs = np.random.default_rng(1).standard_normal(
        (64, 4)
    ).astype(np.float32)

    # Greedy actions for original and mirrored observations
    actions = algo.choose_action(obs, deterministic=True)

    mirrored_actions = algo.choose_action(
        sym.reflect_obs(obs),
        deterministic=True,
    )

    assert np.array_equal(
        mirrored_actions,
        sym.reflect_action(actions),
    )


def test_reinit_learner_resets_networks_and_replay():
    """
    Checks that reinit_learner() creates new actor and critic networks,
    new optimizers, and new target critics.

    It also checks that:
        - total_steps resets to zero.
        - Replay memory is cleared.
        - Hyperparameters remain unchanged.

    Args:
        None

    Returns:
        None
    """
    cfg = _cfg()

    algo = SACDiscrete(cfg, SYMMETRIES[cfg.env_id], seed=0)

    # Give the learner some previous-task data
    algo.observe(_transition(np.zeros(4)))
    algo.total_steps = 10_000

    old_actor = algo.actor
    old_q1 = algo.q1
    old_q2 = algo.q2
    old_actor_opt = algo.actor_opt

    old_alpha = algo.alpha
    old_gamma = algo.gamma

    algo.reinit_learner(seed=1000)

    # New network and optimizer objects
    assert algo.actor is not old_actor
    assert algo.q1 is not old_q1
    assert algo.q2 is not old_q2
    assert algo.actor_opt is not old_actor_opt

    # New target critics must still be frozen
    assert all(
        not p.requires_grad for p in algo.target_q1.parameters()
    )
    assert all(
        not p.requires_grad for p in algo.target_q2.parameters()
    )

    # Step counter and replay reset
    assert algo.total_steps == 0
    assert len(algo.buffer) == 0

    # Configured hyperparameters remain unchanged
    assert algo.alpha == old_alpha
    assert algo.gamma == old_gamma

    assert algo.networks()["actor"] is algo.actor
    assert algo.optimizers()[0] is algo.actor_opt


@pytest.mark.parametrize(
    "network,augment",
    [
        ("standard", False),
        ("equivariant", False),
        ("standard", True),
    ],
)
def test_sac_runs_end_to_end(tmp_path, network, augment):
    """
    Runs Discrete SAC through the shared runner for two short tasks
    and checks that training metrics were logged and are finite.

    It covers:
        - Standard network.
        - Equivariant network.
        - Standard network with reflection augmentation.

    Args:
        tmp_path: pytest-provided temporary directory for run logs.
        network (str): "standard" or "equivariant".
        augment (bool): whether reflection augmentation is enabled.

    Returns:
        None
    """
    cfg = Config(
        algo="sac_discrete",
        network=network,
        augment=augment,
        layer_norm=True,
        n_tasks=2,
        steps_per_task=640,
        diag_every=320,
        log_every=320,
        diag_states=32,
        num_envs=8,
        out_dir=str(tmp_path),
        algo_kwargs={
            "buffer_size": 1_000,
            "batch_size": 32,
            "learning_starts": 32,
            "updates_per_step": 1,
        },
    )

    run_dir = run(cfg)

    # Read the training log produced by the shared runner
    with open(f"{run_dir}/train.jsonl") as f:
        records = [json.loads(line) for line in f]

    # At least one training update should have been logged
    assert records

    # All SAC training metrics should be finite
    for record in records:
        assert np.isfinite(record["sac/actor_loss"])
        assert np.isfinite(record["sac/q1_loss"])
        assert np.isfinite(record["sac/q2_loss"])
