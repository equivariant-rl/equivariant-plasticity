"""
Unit and integration tests for continual reinforcement learning environments.

This test suite: 
- Validates environment dynamics
- Symmetry properties (reflection invariance for states, actions, and rewards)
- Physics parameter updates (CarPole cached mass and length quantities)
- Task sequence reproducibility
- The behavior of task scheduling wrappers and clocks
"""

import gymnasium as gym
import numpy as np
import pytest

from src.envs import (
    ENV_SPECS, 
    SYMMETRIES, 
    TaskClock, 
    TaskScheduleWrapper, 
    apply_task, 
    sample_task_sequence
)

ENV_IDS = ["CartPole-v1", "Acrobot-v1"]

def _random_state(env_id, rng): 
    """
    Generates a valid random state vector tailored to the specific environment 
    dynamics. 

    Args: 
        env_id (str): The identifier of the Gymnasium environment.
        rng (np.random.Generator): Random number generator instance.

    Returns: 
        np.ndarray: A randomized state array for the environment.
    """
    # CarPole requires bounds within stable operational limits
    # State format: [cart position, cart velocity, pole angle (rad), pole angular velocity]
    if env_id == "CartPole-v1":
        return rng.uniform([-2.0, -2.0, -0.15, -2.0], [2.0, 2.0, 0.15, 2.0]) 

    # Acrobot state bounds for angles and angular velocities [theta1, theta2, w1, w2]
    return rng.uniform(-3.0, 3.0, size = 4)   # [theta1, theta2, w1, w2]

@pytest.mark.parametrize("env_id", ENV_IDS)
def test_dynamics_are_mirror_symmetric(env_id): 
    """
    Validates that stepping from a state and its reflected counterpart yields
    mirrored observations and identical rewards, and termination flags.

    Args: 
        env_id (str): The identifier of the Gymnasium environment being tested.

    Returns: 
        None
    """
    sym = SYMMETRIES[env_id]
    rng = np.random.default_rng(0) 

    # Iterate through a sampled task sequence to test across varied dynamics
    for task in sample_task_sequence(env_id, n_tasks = 6, seed = 0): 
        env = gym.make(env_id)
        apply_task(env_id, env, task)

        # Run multiple random steps to test symmetry across diverse state configurations
        for _ in range(25): 
            s = _random_state(env_id, rng) 
            a = int(rng.integers(sym.n_actions)) 

            # Step 1: Execute action from the original state
            env.reset(seed = 0) 
            env.unwrapped.state = s.copy()
            obs1, r1, term1, _, _ = env.step(a)

            # Step 2: Execute reflected action from the mirror state
            env.reset(seed = 0) 
            # For these domains, reflection symmetry is accurately captured by negating all
            # position, velocity, and angle variables (-s).
            env.unwrapped.state = -s  # both envs: mirror state is the negated state variables

            obs2, r2, term2, _, _ = env.step(int(sym.reflect_action(a)))

            # Assert that the resulting observations, rewards, and terminations match mirror expectations
            np.testing.assert_allclose(sym.reflect_obs(obs1), obs2, atol = 1e-5)

            assert r1 == r2 and term1 == term2

@pytest.mark.parametrize("env_id", ENV_IDS)
def test_shaped_reward_is_mirror_invariant(env_id): 
    """ 
    Assesses whether shaped reward functions return identical values for original and
    reflection-transformed observations.
    
    Args: 
        env_id (str): The identifier of the Gymnasium environment being tested.

    Returns: 
        None
    """
    sym, es = SYMMETRIES[env_id], ENV_SPECS[env_id]
    rng = np.random.default_rng(1)

    # Iterate over different task configurations in the sequence
    for task in sample_task_sequence(env_id, n_tasks = 6, seed = 1):

        # Evaluate multiple random observations per task to verify reward symmetry
        for _ in range(20): 
            # Generate random normalized observation space vector
            obs = rng.uniform(-1, 1, size = sym.obs_dim).astype(np.float32)

            # Compute reward for original vs reflected observation
            r1 = es.reward_fn(obs, 1.0, task.reward_weights)
            r2 = es.reward_fn(sym.reflect_obs(obs), 1.0, task.reward_weights) 

            # Shaped reward must be invariant under symmetry transformation
            assert np.isclose(r1, r2)

def test_cartpole_cached_quantities_updated():
    """
    Verifies that CartPole physical cached quantities (such as total mass and polemass length)
    update correctly when a task parameter's update is applied.

    Args: 
        None

    Returns: 
        None
    """
    # Instantiate environment and select a non-nominal task from the sequence
    env = gym.make("CartPole-v1")
    task = sample_task_sequence("CartPole-v1", 3, seed = 0)[2]

    # Apply the sampled task parameters to update environment
    apply_task("CartPole-v1", env, task)

    # Get the underlying Gymnasium environment (unwrapped) and verify cached properties
    u = env.unwrapped
    assert np.isclose(u.total_mass, u.masspole + u.masscart)
    assert np.isclose(u.polemass_length, u.masspole * u.length) 

@pytest.mark.parametrize("env_id", ENV_IDS)
def test_sequence_reproducible_and_starts_nominal(env_id):
    """
    Tests that generated task sequences are fully deterministic and reproducible
    given a fixed seed, and that they always initialize with nominal task parameters.

    Args: 
        env_id (str): The identifier of the Gymnasium environment being tested.

    Returns: 
        None
    """
    # Generate two task sequences using the exact same random seed
    a = sample_task_sequence(env_id, 5, seed = 3) 
    b = sample_task_sequence(env_id, 5, seed = 3) 

    # Assert that the parameter configurations across both sequences are identical
    assert [t.params for t in a] == [t.params for t in b]

    # Verify that the very first task in the sequence default to the nominal environment specs
    assert a[0].params == ENV_SPECS[env_id].nominal

def test_clock_wrapper_switch_tasks_on_reset():
    """
    Checks that the TaskClock and TaskScheduleWrapper properly advance through tasks
    based on environment steps and successfully clamp at the final task.

    Args: 
        None

    Returns: 
        None
    """
    # Sample a task sequence and initialize a clock that switches tasks every 10 steps
    tasks = sample_task_sequence("CartPole-v1", 3, seed = 0) 
    clock = TaskClock(tasks, steps_per_task = 10) 
    env = TaskScheduleWrapper(gym.make("CartPole-v1"), "CartPole-v1", clock)

    # Reset the wrapped environment and run a loop stepping through the simulation
    env.reset(seed = 0)
    for _ in range(25):
        _, _, term, trunc, info = env.step(env.action_space.sample())
        assert "base_reward" in info 
        if term or trunc: 
            env.reset()

    # Verify that the task clock has advanced appropriately based on step counts
    assert clock.task_id == 2
    _, info = env.reset()
    assert info["task_id"] == 2

    # Tick the clock far beyond the total schedule duration to test upper bounds
    clock.tick(1000) 

    # Confirm that the task ID clamps at the final task and marks the schedule as done
    assert clock.task_id == 2 and clock.done # clamps at the last task