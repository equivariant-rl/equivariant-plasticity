"""
Tests for the config, multi-env, and running using the random-policy 
algorithm (which is really just an empty algorithm used to test if the
pipeline runs correctly; i.e. no learning, just testing run flow).
"""

import json
import numpy as np
import pytest

from src.config import Config
from src.envs import MultiEnv, TaskClock, sample_task_sequence
from src.runner import run

def _read(path):
    """
    Reads a JSON-lines file into a list of dicts.

    Args: 
        path (str): path to a .jsonl file.

    Returns: 
        list[dict]: one dict per line.
    """
    # Parse each newline-delimited JSON record into Python dictionary
    with open(path) as f: 
        return [json.loads(line) for line in f]

def test_random_pipeline_end_to_end(tmp_path): 
    """
    Runs a small 3-task experiment and checks the logs: every task produced
    episodes, diagnostics land on the expected steps, and the snapshot at 
    each boundary is labeled with the last that just finished.

    Args: 
        tmp_path: pytest-provided temporary directory for the run's logs.

    Returns: 
        None
    """
    # Configure a lightweight 3-task run (600 total steps) with an equivariant network
    cfg = Config(algo="random", network="equivariant", n_tasks=3, steps_per_task=200,
                 diag_every=100, log_every=100, diag_states=32, num_envs=2, out_dir=str(tmp_path))

    # Execute the full training loop 
    run_dir = run(cfg) 
    # Load the generated episode
    eps = _read(f"{run_dir}/episodes.jsonl")
    # Load the diagnostic logs
    diag = _read(f"{run_dir}/diagnostics.jsonl")

    # Check that every task produced episodes
    assert {e["task_id"] for e in eps} == {0, 1, 2}

    # Check every logged episode lasted at least one step and got positive unshaped reward
    assert all(e["length"] >= 1 and e["base_return"] >= 1 for e in eps)

    # Check that the diagnostics were recorded at step 0 and every 100 steps through step 600
    assert [d["global_step"] for d in diag] == [0, 100, 200, 300, 400, 500, 600]

    # Check boundary snapshots (steps 200 and 400) are attributed to the task that just ended
    assert [d["task_id"] for d in diag] == [0, 0, 0, 1, 1, 2, 2]

    # Check that the dormant fraction stays within valid probability bounds [0, 1]
    assert all(0.0 <= d["dormant/mean"] <= 1.0 for d in diag)

def test_fresh_per_task_runs(tmp_path):
    """
    Checks that the fresh-agent reference mode (re-initializing the algorithm at each 
    task) runs to completion and still logs diagnostics on schedule.

    Args: 
        tmp_path: pytest-provided temporary directory for the run's logs.

    Returns: 
        None
    """
    # Configure a 2-task run (200 total steps) that resets the agent on each task switch
    cfg = Config(algo = "random", network = "standard", n_tasks = 2, 
                 steps_per_task = 100, diag_every = 50, diag_states = 16, 
                 fresh_per_task = True, out_dir = str(tmp_path))

    # Run the 2-task run
    run_dir = run(cfg) 

    # Check that we got 5 diagnostic snapshots: step 0 plus steps 50, 100, 150, and 200
    assert len(_read(f"{run_dir}/diagnostics.jsonl")) == 5

def test_config_validation():
    """
    Checks that inconsistent step schedules and unknown network kinds are rejected.

    Args: 
        None

    Returns: 
        None
    """
    # Rejects schedules where steps_per_task is not evenly distributed by diag_every
    with pytest.raises(ValueError):
        # 1001 is not a multiple of 500
        Config(steps_per_task=1001, diag_every=500).validate()

    # Reject unrecognized network architectures
    with pytest.raises(ValueError): 
        Config(network = "invalid").validate()

def test_multienv_truncates_at_task_boundary():
    """
    Checks that the episode running when the clock crosses a task boundary is truncated,
    recorded with cut = True, and that the next episode uses the new task.

    Args: 
        None

    Returns:
        None
    """
    # Sample a 2-task CartPole seuqence and set each task duration to 5 steps
    tasks = sample_task_sequence("CartPole-v1", 2, seed = 0)

    # Create a single-environment MultiEnv wrapper driven by the 5-step TaskClock
    env = MultiEnv("CartPole-v1", TaskClock(tasks, steps_per_task = 5), 1, seed = 0) 
    env.reset()

    # Step through all 5 steps of task 0 using action 0
    for t in range(5): 
        res, eps = env.step(np.array([0]))

        # Before the 5th step (t = 0...3), the episode should still be active and untruncated
        if t < 4: 
            assert not res["truncated"][0] and not eps

    # Check that on the 5th step, the boundary triggers a truncation 
    assert res["truncated"][0] and not res["terminated"][0]

    # Check that the finished episode is flagged as cut at task boundary 0 with full length 5
    assert eps[0]["cut"] and eps[0]["task_id"] == 0 and eps[0]["length"] == 5

    # Check that the underlying sub-environment has switched to task index 1 after auto-reset
    assert env.envs[0]._applied == 1

def test_load_config_with_overrides(tmp_path):
    """
    Checks that a YAMl file is laoded, command-line overrides over file values, 
    and mispelled keys are rejected.

    Args: 
        tmp_path: pytest-provided temporary directory for the YAML file.
    
    Returns: 
        None
    """
    from src.config import load_config

    # Write a small config file with three settings
    p = tmp_path / "c.yaml"
    p.write_text("algo: random\nsteps_per_task: 1000\ndiag_every: 500\n")

    # Overrides are applied on top of whatever the file says
    cfg = load_config(str(p), {"network": "equivariant", "seed": 3})
    assert cfg.steps_per_task == 1000                       # taken from the file
    assert cfg.network == "equivariant" and cfg.seed == 3    # overrides applied

    # A misspelled key must fail loudly instead of being silently ignored
    with pytest.raises(ValueError):
        load_config(str(p), {"str_per_task": 1})