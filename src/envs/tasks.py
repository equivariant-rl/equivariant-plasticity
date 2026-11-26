"""
Task specifications, environment parameter mutation, and task sequence generation.

This module: 
- Defines data structures for TaskSpec and EnvSpec,
- Implements physics parameter injection and caching refresh for Gymnasium environments (CartPole and Acrobot), 
- Provides mirror-invariant reward shaping functions, and 
- Supports reproducible task sequence sampling for continual reinforcement learning experiments.

Tasks: a TaskSpec is a set of physics parameters plus reward weights. 

Mirror invariant: masses, lengths, gravity, force magnitude, |x| and |theta| 
penalities, so every task in a sequence keeps the Z2 symmetry.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable
import numpy as np

@dataclass
class TaskSpec:
    """
    Encodes an individual task configuration consisting of physical environment parameters
    and task-specific reward weights.
    """
    task_id: int
    params: dict = field(default_factory = dict) 
    reward_weights: dict = field(default_factory = dict) 
    swap_actions: bool = False                                  # apply the reflection's action permutation before stepping (symmetry-preserving)

# ********** CARTPOLE **********

def _apply_cartpole(env, spec: TaskSpec):
    """
    Applies sampled task parameters to a CartPole environment and updates internal 
    Gymnasium physics cached quantities.

    Args: 
        env (gym.Env): the target CartPole environment instance.
        spec (TaskSpec): task specification containing physical parameter values.

    Returns: 
        None
    """
    # Extract underlying unwrapped environment instance
    u = env.unwrapped

    # Update physical properties from task spec parameters
    u.gravity = spec.params["gravity"]
    u.masscart = spec.params["masscart"]
    u.masspole = spec.params["masspole"]
    u.length = spec.params["length"]        # half pole length in Gymnasium
    u.force_mag = spec.params["force_mag"]

    # Gymnasium caches these at __init__, so they must be recomputed to
    # keep correct equations of motion when parameters change.
    u.total_mass = u.masspole + u.masscart
    u.polemass_length = u.masspole * u.length

def _cartpole_reward(obs, base_reward, w): 
    """
    Mirror-invariant shaping: penalize absolute position |x| and pole angle |theta| 
    (both even functions invariant under Z2 reflection).

    Args: 
        obs (np.ndarray): Environment observation vector [x, x_dot, theta, theta_dot].
        base_reward (float): Raw reward returned by the environment step.
        w (dict): Reward weight scaling parameters.

    Returns: 
        float: Shaped reward value.
    """
    # Unpack observation components
    x, _, theta, _ = obs

    # Subtract penalties proportional to absolute distance from center and vertical alignment.
    return base_reward - w["w_x"] * abs(x) / 2.4 - w["w_theta"] * abs(theta) / 0.2095

# ********************

# ********** ACROBOT **********
def _apply_acrobot(env, spec: TaskSpec):
    """
    Applies sampled task parameters to an Acrobot environment and updates link 
    center-of-mass positions.

    Args: 
        env (gym.Env): the target Acrobot environment instance.
        spec (TaskSpec): task specification containing physical parameter values.

    Returns: 
        None
    """
    # Extract underlying unwrapped environment and parameter dictionary.
    u = env.unwrapped
    p = spec.params

    # Update link lengths and masses
    u.LINK_LENGTH_1, u.LINK_LENGTH_2 = p["LINK_LENGTH_1"], p["LINK_LENGTH_2"]
    u.LINK_MASS_1, u.LINK_MASS_2 = p["LINK_MASS_1"], p["LINK_MASS_2"]

    # Keep center of mass at the midpoint of each link
    u.LINK_COM_POS_1 = 0.5 * u.LINK_LENGTH_1
    u.LINK_COM_POS_2 = 0.5 * u.LINK_LENGTH_2

def _identity_reward(obs, base_reward, w):
    """
    Returns the raw base reward without modification (identity shaping).

    Args: 
        obs (np.ndarray): Environment observation vector.
        base_reward (float): raw reward returned by the environment step.
        w (dict): reward weight parameters.

    Returns:
        float: unmodified base reward.
    """
    return base_reward

# ********************

@dataclass(frozen=True) 
class EnvSpec:
    """
    Defines baseline metadata, scaling ranges, and handler hooks for a benchmark
    environment family.
    """
    nominal: dict
    scale_range: dict               # param -> (lo, hi) multiplicative range, log-uniform
    reward_weight_names: tuple      # each sampled U[0, 1]; task 0 uses all zeros
    apply: Callable
    reward_fn: Callable

# Registry mapping environment IDs to their corresponding EnvSpec configurations
ENV_SPECS = {
    "CartPole-v1": EnvSpec(
        nominal = dict(gravity = 9.8, masscart = 1.0, masspole = 0.1, length = 0.5, force_mag = 10.0),
        scale_range = dict(gravity = (0.7, 1.5), masspole = (0.5, 3.0),
                           length = (0.5, 2.0), force_mag = (0.7, 1.5)),
        reward_weight_names = ("w_x", "w_theta"),
        apply = _apply_cartpole,
        reward_fn = _cartpole_reward,
    ),
    "Acrobot-v1": EnvSpec(
        nominal = dict(LINK_LENGTH_1 = 1.0, LINK_LENGTH_2 = 1.0, LINK_MASS_1 = 1.0, LINK_MASS_2 = 1.0),
        scale_range = dict(LINK_LENGTH_1 = (0.7, 1.5), LINK_LENGTH_2 = (0.7, 1.5),
                           LINK_MASS_1 = (0.7, 1.5), LINK_MASS_2 = (0.7, 1.5)),
        reward_weight_names = (),
        apply = _apply_acrobot,
        reward_fn = _identity_reward,
    ),
}

def apply_task(env_id: str, env, spec: TaskSpec):
    """
    Dispatches task parameter injection to the appropriate environment updater function.

    Args: 
        env_id (str): String identifier of the environment (e.g., "CartPole-v1").
        env (gym.Env): the environment instance to modify.
        spec (TaskSpec): task specification containing parameters to apply. 

    Returns: 
        None
    """
    ENV_SPECS[env_id].apply(env, spec)

def sample_task_sequence(env_id: str, n_tasks: int, seed: int, change_reward: bool = True,
                         swap_prob: float = 0.0):
    """
    Generates a deterministic sequence of tasks where task 0 represents nominal parameters
    and subsequent tasks apply log-uniform scale variations to physical properties.

    Args: 
        env_id (str): String identifier of the environment.
        n_task (int): total number of tasks in the sequence.
        seed (int): random seed ensuring identical sequences across algorithm runs.
        change_reward (bool): whether to sample task-specific reward weights (default: True).
        swap_prob (float): probability that each task after task 0 swaps the action labels.
            Drawn from a separate RNG, so swap_prob = 0 gives exactly the same sequence as before.

    Returns: 
        list[TaskSpec]: ordered list of generated task specifications.
    """
    es = ENV_SPECS[env_id]

    # Initialize a deterministic random number generator using the provided seed
    rng = np.random.default_rng(seed)

    # separate stream for swaps, so adding swaps never changes the physics and reward draws
    swap_rng = np.random.default_rng([seed, 1])

    # Task 0 is always the nominal environment setup with zeroed shaping weights
    zero_w = {k: 0.0 for k in es.reward_weight_names}
    tasks = [TaskSpec(0, dict(es.nominal), zero_w)]

    # Generate subsequent tasks with randomized physical parameter shifts
    for i in range(1, n_tasks):
        params = dict(es.nominal) 

        # Sample parameters log-uniformly within specified scale bounds
        for k, (lo, hi) in es.scale_range.items():
            params[k] = es.nominal[k] * float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

        # Sample reward weights uniformly between 0 and 1, if enabled
        w = {k: (float(rng.uniform(0, 1)) if change_reward else 0.0) for k in es.reward_weight_names}
        
        swap = bool(swap_rng.random() < swap_prob)
        tasks.append(TaskSpec(i, params, w, swap_actions=swap))

    return tasks