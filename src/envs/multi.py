"""
N task-scheduled envs sharing one TaskClock, stepped in a plain loop.

step() returns (transition_arrays, episode_records):
    next_obs        obs to act on next (already reset where an episode ended)
    real_next_obs   true next obs (terminal obs where an episode ended) -> use for bootstrapping
    reward          shaped reward; terminated/truncated flags per env

When the clock crosses a task boundary, all in-flight episodes are truncated and reset
under the new task, so per-task statistics are clean. 
- Those episode carry cut = True. 

Episode records use the UNSHAPED return (comparable across tasks).
"""
from __future__ import annotations
import numpy as np
from .schedule import make_env_fn

class MultiEnv: 
    """
    A minimal vector environment: a list of task-scheduled envs stepped one after another
    in the same process. It replaces Gymnasium's vector envs so we control auto-reset 
    behavior and task-boundary handling exactly.
    """
    def __init__(self, env_id: str, clock, n: int, seed: int):
        """
        Builds n wrapped environments that all share one TaskClock.

        Args: 
            env_id (str): Gymnasium id, e.g. "CartPole-v1".
            clock (TaskClock): shared clock deciding which task is active.
            n (int): number of parallel environments.
            seed (int): base seed; env i is seeded with seed + i on reset().

        Returns: 
            None
        """
        self.clock = clock
        self.seed = seed

        # Instantiate n environments sharing the same task clock
        self.envs = [make_env_fn(env_id, clock)() for _ in range(n)]

        # Track unshaped returns and lengths for running episodes across all envs
        self.ep_return = np.zeros(n)            # unshaped return of each running episode
        self.ep_len = np.zeros(n, dtype=int)     # length of each running episode

    @property
    def n(self) -> int: 
        """
        Number of parallel environments.

        Args: 
            None.

        Returns:
            int: Count of environments.
        """
        return len(self.envs)

    def reset(self):
        """
        Resets every environment with distinct seeds and clears the episode counters.

        Args: 
            None

        Returns: 
            np.ndarray: Initial observations, shape [n, obs_dim], float32.
        """
        # Reset each environment with an offset seed and extract its initial observation 
        obs = [e.reset(seed = self.seed + i)[0] for i, e in enumerate(self.envs)]

        # Reset tracking statistics
        self.ep_return[:] = 0
        self.ep_len[:] = 0

        # Stack observations into a single batch array
        return np.stack(obs).astype(np.float32)

    def step(self, actions): 
        """
        Steps every environment once, advancing the shared clock by n. Finished 
        episodes are recorded and their environment is reset immediately. 

        If the clock crossed a task boundary during this step, every still-running 
        episode is truncated so no episode spans two tasks.

        Args: 
            actions (np.ndarray): integer action for each environment, shape [n].

        Returns:
            tuple: (out, episodes). out is a dict with next_obs (post-reset, what
                to act on next), real_next_obs (true next observation, use for bootstrapping),
                reward (shaped), terminated and truncated flags, episodes is a list of 
                dicts with task_id, base_return (unshaped), length, and cut (True if 
                truncated by a task boundary).
        """
        n = self.n

        # Get the task ID prior to stepping to detect task boundary crossings
        tid_before = self.clock.task_id

        real_next = []
        reward = np.zeros(n, dtype = np.float32)
        term = np.zeros(n, dtype = bool) 
        trunc = np.zeros(n, dtype = bool)
        task_ids = np.zeros(n, dtype = int) 

        # Step each environment: the wrapper ticks the shared clock once per call
        for i, (env, a) in enumerate(zip(self.envs, actions)):
            o, r, te, tr, info = env.step(int(a))

            # Store transition results for environment i
            real_next.append(o) 
            reward[i] = r
            term[i] = te
            trunc[i] = tr
            task_ids[i] = info["task_id"]

            # Accumulate unshaped return and step count
            self.ep_return[i] += info["base_reward"]
            self.ep_len[i] += 1

        # Did the clock move to a new task during this step batch?
        crossed = self.clock.task_id != tid_before

        next_obs = []
        episodes = []

        for i, env in enumerate(self.envs):
            # A running episode at a boundary is cut short (truncation, not termination)
            cut = crossed and not (term[i] or trunc[i])

            if cut: 
                trunc[i] = True

            o = real_next[i]

            # If the episode ended naturally or was cut by a task boundary
            if term[i] or trunc[i]: 
                # Record the finished episode, then start a new one under the (possibly new) task
                episodes.append(dict(
                    task_id = int(task_ids[i]), 
                    base_return = float(self.ep_return[i]),
                    length = int(self.ep_len[i]), 
                    cut = bool(cut)
                ))

                # Reset counters for the next episode on this environment slot
                self.ep_return[i] = 0
                self.ep_len[i] = 0
                # Auto-reset the environment
                o, _ = env.reset()

            next_obs.append(o)

        # Package outputs into dictionaries expected by training loops
        out = dict(next_obs = np.stack(next_obs).astype(np.float32),
                   real_next_obs = np.stack(real_next).astype(np.float32),
                   reward = reward,
                   terminated = term,
                   truncated = trunc)

        # Return the transitions batch dictionary and the list of completed episode records
        return out, episodes
