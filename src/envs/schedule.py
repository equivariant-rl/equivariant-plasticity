"""
Continual reinforcement learning environment scheduling and wrappers.

This module provides utilities for tracking task progressions over time (TaskClock),
wrapping Gymnasium environments to dynamically swap task parameters and apply 
reward shaping (TaskScheduleWrapper), and generating environment thunks for
vectorized training.
"""
from __future__ import annotations

import gymnasium as gym 

from .tasks import ENV_SPECS, TaskSpec, apply_task
from .symmetry import SYMMETRIES

class TaskClock:
    """
    Tracks global time and maps elapsed steps to active task indices in a continual 
    learning sequence.
    """
    def __init__(self, tasks: list[TaskSpec], steps_per_task: int):
        """
        Initializes the TaskClock with a sequence of tasks and duration per task.

        Args:
            tasks (lis[TaskSpec]): Ordered sequence of tasks to transition through.
            steps_per_task (int): Number of environment steps allocated to each task.

        Returns: 
            None
        """
        # Store the task sequence specification list
        self.tasks = tasks

        # Store the fixed step budget assigned to each individual task
        self.steps_per_task = steps_per_task

        # Initialize the global environment step counter to zero
        self.global_step = 0

    @property
    def task_id(self) -> int: 
        """
        Calculates the current task index based on the global step count, clamping 
        at the final task.

        Args: 
            None

        Returns: 
            int: The index of the current active task.
        """
        # Divide global steps by step duration to find task index, and clamp
        # using min() so it doesn't exceed the last task index.
        active_index = self.global_step // self.steps_per_task
        max_index = len(self.tasks) - 1
        return min(active_index, max_index)

    @property
    def total_steps(self) -> int: 
        """
        Computes the total number of steps across the entire task schedule.

        Args: 
            None

        Returns: 
            int: Total duration of the task sequence in steps.
        """
        # Multiply step duration per task by total number of tasks in sequence
        return self.steps_per_task * len(self.tasks) 

    @property
    def done(self) -> bool:
        """
        Checks whether the global step count has reached or exceed the total schedule duration.

        Args: 
            None

        Returns: 
            bool: True if all tasks in the schedule have been completed.
        """
        # Compare current global progress against total required steps
        return self.global_step >= self.total_steps

    def tick(self, n: int = 1):
        """
        Advances the global step counter by a given number of steps.

        Args: 
            n (int): Number of steps to advance the clock (default: 1).

        Returns:
            None
        """
        # Increment the global step counter by specified step number
        self.global_step += n

class TaskScheduleWrapper(gym.Wrapper):
    """
    Gymnasium wrapper that dynamically updates environment physics parameters 
    and applies task-specific reward shaping based on a TaskClock schedule.
    """
    def __init__(self, env, env_id: str, clock: TaskClock):
        """
        Initializes the schedule wrapper with an environment, its identifier, and a
        task clock.

        Args: 
            env (gym.Env): the base Gymnasium environment to wrap.
            env_id (str): String identifier of the environment.
            clock (TaskClock): the task clock managing the schedule progression.

        Returns: 
            None
        """
        # Initialize the base Gymnasium wrapper class
        super().__init__(env)

        # Save the environment ID, clock reference, and environment specification functions
        self.env_id = env_id
        self.clock = clock
        self._spec_fns = ENV_SPECS[env_id]

        # Action permutation of the env's reflection, applied on tasks with swap_actions = True
        self._swap_perm = SYMMETRIES[env_id].action_perm

        # Track which task index is currently applied to avoid re-applications
        self._applied = -1

        # Apply the initial task parameters corresponding to the starting task ID
        self._apply(self.clock.task_id) 

    def _apply(self, task_id: int):
        """
        Applies a specific task's parameters to the underlying environment.

        Args: 
            task_id (int): Index of the task specification to load and apply.

        Returns: 
            None
        """
        # Get the target TaskSpec object from the clock's task list
        self._current = self.clock.tasks[task_id]

        # Apply physical parameters of the task onto the underlying environment instance
        apply_task(self.env_id, self.env, self._current)

        # Update the tracking variable to reflect the newly applied task ID
        self._applied = task_id

    def reset(self, **kwargs):
        """
        Resets the environment, ensuring the correct active task parameters are applied
        if the clock has transitioned to a new task.

        Args: 
            **kwargs: Additional keyword arguments passed to the base environment reset.
        
        Returns: 
            tuple: Observation and info dictionary containing the current task ID.
        """
        # Check if the clock has advanced to a new task since the last episode reset
        if self._applied != self.clock.task_id:
            # Re-apply the new task physics to the environment if the task ID changed
            self._apply(self.clock.task_id)

        # Reset the underlying base environment and retrieve initial observation and info
        obs, info = self.env.reset(**kwargs)

        # Inject the active task identifier into the info dictionary for logging/tracking
        info["task_id"] = self._applied

        return obs, info

    def step(self, action): 
        """
        Executes a step in the environment, advances the task clock, logs base rewards, and
        applies task-specific reward shaping.

        Args: 
            action: Action to take in the environment.

        Returns: 
            tuple: (observation, shaped_reward, terminated, truncated, info)
        """
        # Swapped task: relabel the action with the reflection's permutation (keeps the env mirror-symmetric)
        if self._current.swap_actions: 
            action = self._swap_perm[int(action)]

        # Step the underlying base environment using the provided action
        obs, reward, terminated, truncated, info = self.env.step(action) 

        # Advance the global task clock by 1 step after environment interaction
        self.clock.tick(n = 1)

        # Record the unshaped base reward and current task ID in the info dict
        info["base_reward"] = reward
        info["task_id"] = self._applied

        # Compute the task-specific reward using observation, base reward, and
        # task reward weights
        reward = self._spec_fns.reward_fn(obs, reward, self._current.reward_weights)
        return obs, reward, terminated, truncated, info

def make_env_fn(env_id: str, clock: TaskClock):
    """
    Generates a callable thunk that instantiates a wrapper task-scheduled environment . 
    Used in vectorized environment creation.

    Args: 
        env_id (str): String identifier of the Gymnasium environment.
        clock (TaskClock): the task clock schedule instance.

    Returns:
        Callable: a thunk function returning a configured TaskScheduleWrapper instance.
    """
    def _thunk(): 
        """
        Instantiates and returns a configured TaskScheduleWrapper instance.

        Args: 
            None

        Returns: 
            The wrapped env.
        """
        # Create a fresh base Gymnasium environment instance
        base_env = gym.make(env_id)

        # Wrap the environment with the task schedule manager and return it
        return TaskScheduleWrapper(base_env, env_id, clock)

    return _thunk