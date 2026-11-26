"""
The training loop, shared by every algorithm.
"""

from __future__ import annotations 
import os
import numpy as np
import torch
import time

from src.algorithms import make_algorithm
from src.config import Config
from src.diagnostics import compute_diagnostics
from src.envs import SYMMETRIES, MultiEnv, TaskClock, make_env_fn, sample_task_sequence
from src.logger import Logger
from src.utils import set_seed

from collections import deque
from src.interventions import redo

from src.utils import provenance, set_seed

from dataclasses import asdict

from datetime import datetime

# Reinit seed = seed + REINIT_SEED_STRIDE * task_id
# The stride is larger than any run seed so a reinitialized network 
# never reuses another run's initial weights.
REINIT_SEED_STRIDE = 1000

# Eval env seed = EVAL_SEED_BASE + EVAL_SEED_STRIDE * task_id + env index
# Every run, condition, and budget point is evaluated on the same start states for 
# a given task
EVAL_SEED_BASE = 10_000
EVAL_SEED_STRIDE = 100

def collect_reference_states(cfg: Config, n_states: int, seed: int = 12345):
    """
    Collects a fixed batch of observations by running a random policy on the
    nominal task. 

    Using the same states for every run of an environment makes diagnostics 
    comparable across algorithms and network kinds. 

    Args: 
        cfg (Config): experiment configuration (env_id and task settings are used).
        n_states (int): number of observations to collect.
        seed (int): seed for both the environment and the random policy.

    Returns: 
        torch.Tensor: observations and their reflections, shape [2 * n_states, obs_dim], float32
    """
    # A one-task sequence is just the nominal environment
    tasks = sample_task_sequence(cfg.env_id, 1, cfg.task_seed, cfg.change_reward)

    # Use a single environment with an infinite step budget so the task never switches
    env = MultiEnv(cfg.env_id, TaskClock(tasks, 10**9), 1, seed) 

    # Local RNG to isolate reference collection from global state
    rng = np.random.default_rng(seed)

    # Unpack batch dimension (num_envs = 1) to store raw 1D observations
    states = [env.reset()[0]]

    # Look up the discrete action space size for the configured environment
    n_actions = SYMMETRIES[cfg.env_id].n_actions

    # Step through the nominal environment using a uniform random policy until n_states
    # are gathered
    while len(states) < n_states: 
        # Sample a single random action (batch size 1) and advance the environment
        res, _ = env.step(rng.integers(n_actions, size = 1))

        # Unpack the batch dimension and record the resulting observation 
        states.append(res["next_obs"][0])

    # Stack the collected 1D arrays into a [n_states, obs_dim] float32 tensor.
    S = torch.as_tensor(np.stack(states), dtype = torch.float32)

    # Look up the environment's reflection symmetry
    sym = SYMMETRIES[cfg.env_id]

    # Close the set under reflection by appending R s for every s, giving [2 * n_states, obs_dim].
    # Standard and equivariant networks are then measured on the same inputs: the equivariant
    # network already sees {s, R s} internally, and duplicated rows leave the dormant fraction, 
    # srank, and erank unchanged.
    return torch.cat([S, sym.reflect_obs(S)])

def save_checkpoint(algo, run_dir: str, task_id: int) -> str: 
    """
    Saves the weights of every network the algorithm exposes at the end of one task,
    so plasticity probes can be run offline on the network as it was at each boundary.

    Args: 
        algo (Algorithm): the agent whose networks are saved.
        run_dir (str): this run's log folder.
        task_id (int): the task that just finished.

    Returns: 
        str: path of the saved checkpoint file.
    """
    # One file per task, zero-padded so files sort in task order
    path = os.path.join(run_dir, f"ckpt_task{task_id:02d}.pt")

    # Map each network name (e.g., "q") to its weights
    torch.save({name: net.state_dict() for name, net in algo.networks().items()}, path)

    return path

def evaluate_greedy(algo, cfg: Config, task, task_id: int, n_episodes: int) -> np.ndarray: 
    """
    Runs n_episodes greedy episodes of the current agent on one task, in parallel,
    and returns their unshaped returns. 

    Uses its own clock pinned to the task, so it never advances the training clock, 
    and calls choose_action(deterministic=True), so it does not consume the agent's
    exploration RNG.

    Args: 
        algo (Algorithm): the agent to evaluate. 
        cfg (Config): experiment configuration (env_id is used).
        task (TaskSpec): the task to evaluate on.
        task_id (int): index of the task, used to pick the eval seeds.
        n_episodes (int): number of episodes (one per parallel env).

    Returns: 
        np.ndarray: unshaped return of each episode, shape [n_episodes].
    """
    # A one-task clock with an unlimited budget, so the task can never switch during eval
    clock = TaskClock([task], 10**9)
    envs = [make_env_fn(cfg.env_id, clock)() for _ in range(n_episodes)]

    # Same start states for every run and condition on this task 
    seed = EVAL_SEED_BASE + EVAL_SEED_STRIDE * task_id
    obs = np.stack([env.reset(seed=seed + i)[0] for i, env in enumerate(envs)]).astype(np.float32)

    returns = np.zeros(n_episodes) 
    done = np.zeros(n_episodes, dtype=bool)

    # Step every unfinished env until each has finished exactly one episode. Finished 
    # envs still get an action from the batched forward pass, but it is ignored.
    while not done.all():
        actions = algo.choose_action(obs, deterministic=True) 
        for i in np.flatnonzero(~done):
            o, _, terminated, truncated, info = envs[i].step(int(actions[i]))
            returns[i] += info["base_reward"]
            obs[i] = o
            done[i] = terminated or truncated

    return returns

def run(cfg: Config) -> str: 
    """
    Runs one full continual-learning experiment: 
        Builds the task sequence, environments, algorithm, and logger, then 
        loops choose_action -> step -> observe -> update 
        until the clock reaches the end of the last task. 

    Logs episodes, training metrics, diagnostics, and (if configured)
    intervention records.

    Args: 
        cfg (Config): validated experiment configuration.

    Returns: 
        str: path of the folder containing this run's logs.
    """
    # Validate hyperparameters
    cfg.validate()

    # Seed all RNGs for reproducibility
    set_seed(cfg.seed)

    # Look up action/observation space specs and symmetries for this environment
    sym = SYMMETRIES[cfg.env_id]

    # Sample the sequence of non-stationary tasks 
    tasks = sample_task_sequence(cfg.env_id, cfg.n_tasks, cfg.task_seed, cfg.change_reward, cfg.swap_prob)

    # set up the step-based task scheduler
    clock = TaskClock(tasks, cfg.steps_per_task) 

    # Initialize vectorized parallel environments driven by the shared task clock
    envs = MultiEnv(cfg.env_id, clock, cfg.num_envs, cfg.seed) 

    # Initialize experiment logger
    logger = Logger(os.path.join(cfg.out_dir, cfg.run_name), cfg)

    # Record which code, packages, and machine produced this run; start the wall clock
    logger.write_yaml("provenance.yaml", provenance())
    # Record the exact task sequence (physics, reward weights, swaps) for analysis and the appendix
    logger.write_yaml("tasks.yaml", {"tasks": [asdict(t) for t in tasks]})

    t_start = time.perf_counter()

    # Initialize the fixed evaluation states
    ref_states = collect_reference_states(cfg, cfg.diag_states)

    # Initialize the RL algorithm
    algo = make_algorithm(cfg, sym, cfg.seed)

    # Reads 'algo' when called, not when defined, so it follows reinit_per_task="agent" rebuilds.
    def log_diagnostics(step, task): 
        """
        Measures every network the algorithm exposes on the fixed reference states 
        and writes one diagnostics record per network. 

        Args: 
            step (int): current global environment step.
            task (int): task id to label the record with.

        Returns: 
            None
        """
        # Iterate over all exposed models
        for name, net in algo.networks().items():
            # Compute representation and metrics on the fixed reference batch
            d = compute_diagnostics(net, ref_states) 
            logger.log("diagnostics", {"global_step": step, 
                                       "task_id": task, 
                                       "net": name, 
                                       **d})

    def log_eval(step, task): 
        """
        Runs greedy eval of the current agent on one task and writes one eval record. 

        Args: 
            step (int): current global environment step.
            task (int): task id to evaluate on and label the record with. 

        Returns: 
            None
        """
        if cfg.eval_episodes == 0: 
            return 

        returns = evaluate_greedy(algo, cfg, tasks[task], task, cfg.eval_episodes)

        logger.log("eval", {"global_step": step, "task_id": task,
                   "returns": returns.tolist(), "mean_return": float(returns.mean())})

    # Reset environments to get initial observations
    obs = envs.reset()

    # Rolling window of the most recent observations; ReDo measures dormancy on 
    # these because they reflect the task the agent is currently facing
    recent_obs = deque(maxlen=cfg.diag_states)
    recent_obs.extend(obs)

    # Initialize tracking variables
    cur_task = clock.task_id
    next_diag, next_log, last_metrics = cfg.diag_every, cfg.log_every, {}
    # Step of the first intervention (only used when an intervention is configured)
    next_intervene = cfg.intervention_every

    # Record initial (i.e. untrained) network diagnostics at step 0
    log_diagnostics(0, cur_task) 
    log_eval(0, cur_task)

    while not clock.done: 
        # 1) the algorithm picks actions, 2) the envs advance one step (the clock ticks
        # by num_envs)
        action = algo.choose_action(obs) 
        res, episodes = envs.step(action) 

        # 3) hand the transition back; the next_obs is the true next obs (needed to 
        # bootstrap)
        algo.observe(dict(obs = obs, action = action, reward = res["reward"],
                          terminated = res["terminated"], 
                          truncated = res["truncated"],
                          next_obs = res["real_next_obs"]))

        # 4) the algorithm decides whether to do a gradient step now
        metrics = algo.update()
        # Keep the most recent update stats so scheduled logs always have data
        if metrics: 
            last_metrics = metrics

        # Advance observation state and read the updated global step counter
        obs = res["next_obs"]
        recent_obs.extend(obs)
        step = clock.global_step

        # Log finished episodes (unshaped returns, cut flag marks task-boundary truncations)
        for ep in episodes: 
            logger.log("episodes", {**ep, "global_step": step})
        
        # Log the latest training metrics on a fixed step schedule
        if step >= next_log: 
            if last_metrics: 
                logger.log("train", {"global_step": step, "task_id": cur_task, **last_metrics})
            next_log += cfg.log_every

        # Diagnostics on a fixed schedule; labeled with the task that just run, which 
        # matters for the snapshot taken exactly at a task boundary
        if step >= next_diag: 
            log_diagnostics(step, cur_task) 
            log_eval(step, cur_task)
            next_diag += cfg.diag_every

        # ReDo on a fixed schedule: reset dormant neurons in every network on the algorithm 
        if cfg.intervention == "redo" and step >= next_intervene: 
            batch = torch.as_tensor(np.stack(recent_obs), dtype = torch.float32)
            opts = algo.optimizers()
            for name, net in algo.networks().items():
                stats = redo(net, batch, opts, cfg.redo_tau)
                logger.log("intervention", {"global_step": step, "task_id": cur_task, "net": name,
                                            **{f"redo/{k}": v for k, v in stats.items()}})
            next_intervene += cfg.intervention_every

        # Detect a task switch
        # for the fresh-agent reference, restart from scratch 
        if clock.task_id != cur_task: 

            # Save the agent that just finished cur_task, before it is renamed or replaced
            save_checkpoint(algo, logger.run_dir, cur_task)

            cur_task = clock.task_id
            print(f"[{cfg.run_name}] task {cur_task + 1}/{cfg.n_tasks} at step {step}")

            # Reinitialized-agent reference: "network" re-initializes weights + optimizer only;
            # "agent" rebuilds the whole agent
            if cfg.reinit_per_task:
                reinit_seed = cfg.seed + REINIT_SEED_STRIDE * cur_task
                if cfg.reinit_per_task == "network":
                    algo.reinit_learner(reinit_seed) 
                else: 
                    algo = make_algorithm(cfg, sym, reinit_seed)

    # The last task never triggers a switch, so save it here
    save_checkpoint(algo, logger.run_dir, cur_task)

    # Wall time and throughout (including eval and diagnostics, which is the real per-run cost).
    # Written last, so its presence marks a run that finished
    wall = time.perf_counter() - t_start
    logger.log("run_info", {"total_steps": clock.global_step, "wall_seconds": wall,
                            "steps_per_second": clock.global_step / wall,
                            "finished": datetime.now().isoformat(timespec="seconds")})

    # Flush any buffered log records and close file handles
    logger.close()
    return logger.run_dir