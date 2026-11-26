"""
Tests for the config, multi-env, and running using the random-policy 
algorithm (which is really just an empty algorithm used to test if the
pipeline runs correctly; i.e. no learning, just testing run flow).
"""

import json
import numpy as np
import pytest
import torch
import yaml

from src.config import Config
from src.envs import MultiEnv, TaskClock, sample_task_sequence
from src.runner import run, collect_reference_states
from src.algorithms import ALGORITHMS, make_algorithm
from src.envs import SYMMETRIES
from src.algorithms.base import Algorithm
from src.config import Config, load_config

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

def test_reinit_per_task_runs(tmp_path):
    """
    Checks that the reinitialized-agent reference mode (re-initializing the algorithm at each 
    task) runs to completion and still logs diagnostics on schedule.

    Args: 
        tmp_path: pytest-provided temporary directory for the run's logs.

    Returns: 
        None
    """
    # Configure a 2-task run (200 total steps) that resets the agent on each task switch
    cfg = Config(algo = "random", network = "standard", n_tasks = 2, 
                 steps_per_task = 100, diag_every = 50, diag_states = 16, 
                 reinit_per_task = "network", out_dir = str(tmp_path))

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
    # Sample a 2-task CartPole sequence and set each task duration to 5 steps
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
    and misspelled keys are rejected.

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

# Exclude the non-learning "random" baseline so parametrized tests only cover
# trainable algorithms
TRAINABLE = [n for n in ALGORITHMS if n != "random"]

@pytest.mark.parametrize("name", TRAINABLE)
def test_trainable_algorithms_expose_optimizers(name): 
    """
    Verify that every trainable algorithm instantiates and returns valid 
    PyTorch-like optimizers.

    Confirms optimizers() returns a non-empty collection where each item exposes parameters.

    Args: 
        name (str): registered name of the trainable algorithms under test. 

    Returns: 
        None: assertions fail the test if optimizer validation does not pass.
    """
    # Use a small env count to keep instantiation fast while exercising multi-env setup
    cfg = Config(algo=name, num_envs=2)
    algo = make_algorithm(cfg, SYMMETRIES[cfg.env_id], 0)
    opts = algo.optimizers()
    assert len(opts) > 0
    assert all(hasattr(o, "param_groups") for o in opts)

def test_config_validation_new_fields():
    """
    Verify that invalid values for new network and intervention config fields 
    raise ValueError. 

    Tests invalid actor network types, invalid intervention strategies, and 
    non-positive intervals.

    Args: 
        None.
    
    Returns: 
        None: assertions fail the test if expected ValueError exceptions are 
        not raised.
    """
    with pytest.raises(ValueError):
        Config(network_actor="invalid").validate()
    with pytest.raises(ValueError):
        Config(intervention="invalid").validate()
    # ReDo requires a positive step interval between resets.
    with pytest.raises(ValueError):
        Config(intervention="redo", intervention_every=0).validate()

def test_run_names_distinguish_ablations():
    """
    Verify that distinct ablation configurations produce unique run names.

    Constructs default and modified Config variants and asserts all generated 
    names are distinct.

    Args: 
        None

    Returns: 
        None
    """
    names = {
        Config().run_name,
        Config(network_actor="equivariant").run_name,
        Config(network_critic="equivariant").run_name,
        Config(layer_norm=True).run_name,
        Config(hidden=90).run_name,
        Config(intervention="redo", intervention_every=1000).run_name,
    }
    assert len(names) == 6

class _Tester(Algorithm):
    """
    Minimal concrete algorithm, only used to test build_net.

    Provide no-op or empty implementations for abstract methods unrelated to
    the network construction.
    """
    def choose_action(self, obs, deterministic=False): ...
    def observe(self, tr): ...
    def update(self): return {}
    def networks(self): return {}

def test_build_net_respects_per_role_override():
    """
    Verify that build_net respects per-role network overrides while falling back
    to default config.

    Compares mixed actor/critic network configurations against pure standard and
    equivariant baselines.

    Args: 
        None

    Returns: 
        None
    """
    sym = SYMMETRIES["CartPole-v1"]
    std = _Tester(Config(network="standard"), sym, 0)
    eqv = _Tester(Config(network="equivariant"), sym, 0)
    mix = _Tester(Config(network="standard", network_actor="equivariant"), sym, 0)

    # actor takes the override, critic falls back to c.network
    assert type(mix.build_net("action")) is type(eqv.build_net("action"))
    assert type(mix.build_net("value")) is type(std.build_net("value"))
    assert type(mix.build_net("action")) is not type(mix.build_net("value"))

def test_built_net_role_argument():
    """
    Checks that an action-output network built with role="critic" follows network_critic,
    while the default (actor) role keeps following the base network setting.

    Args: 
        None

    Returns: 
        None
    """
    sym = SYMMETRIES["CartPole-v1"]
    a = _Tester(Config(network="standard", network_critic="equivariant"), sym, 0)
    eqv = _Tester(Config(network="equivariant"), sym, 0)
    std = _Tester(Config(network="standard"), sym, 0)
    assert type(a.build_net("action", role="critic")) is type(eqv.build_net("action"))
    assert type(a.build_net("action")) is type(std.build_net("action"))

@pytest.mark.parametrize("env_id", ["CartPole-v1", "Acrobot-v1"])
def test_reference_states_closed_under_reflection(env_id):
    """
    Checks that the diagnostic reference batch holds every collected state
    followed by its reflection, so standard and equivariant networks are 
    measured on the same inputs. 

    Args: 
        env_id (str): environment whose reference states are collected. 

    Returns: 
        None
    """
    # Collect a small reference batch for this environment
    n = 32
    sym = SYMMETRIES[env_id]
    X = collect_reference_states(Config(env_id=env_id), n)

    # The batch holds n states plus their n reflections
    assert X.shape == (2 * n, sym.obs_dim)
    assert X.dtype == torch.float32

    # The second half is exactly the reflection of the first half
    assert torch.equal(X[n:], sym.reflect_obs(X[:n]))

    # Reflecting the whole batch gives the same set of rows (closed under R),
    # with the two halves swapped
    RX = sym.reflect_obs(X)
    assert torch.equal(RX[:n], X[n:])
    assert torch.equal(RX[n:], X[:n])

@pytest.mark.parametrize("reinit", [False, True])
def test_checkpoint_saved_at_every_task(tmp_path, reinit):
    """
    Checks that a run saves one checkpoint per task, and that each checkpoint
    loads back into a reinitialized network, and that the reinitialized-agent reference
    really rebuilds the agent at every task switch.

    Args: 
        tmp_path: pytest-provided temporary directory for the run's logs.
        reinit (bool): whether to run the reinitialized-agent reference

    Returns: 
        None
    """
    # A short 3-task PQN run, so there are real weights to save
    # log_every is larger than the whole run, so no training log lands on a task
    # boundary
    cfg = Config(algo="pqn", network="equivariant", layer_norm=True, n_tasks=3,
                steps_per_task=200, diag_every=100, log_every=10_000, diag_states=16,
                num_envs=2, reinit_per_task="network" if reinit else None, out_dir=str(tmp_path))

    run_dir = run(cfg)

    # Exactly one checkpoint per task, name by task id
    ckpts = sorted(p.name for p in tmp_path.rglob("ckpt_task*.pt"))
    assert ckpts == ["ckpt_task00.pt", "ckpt_task01.pt", "ckpt_task02.pt"]

    # Each checkpoint holds the "q" network and loads into a fresh agent's network
    agent = make_algorithm(cfg, SYMMETRIES[cfg.env_id], seed=0)
    states = [torch.load(f"{run_dir}/{name}") for name in ckpts]
    for state in states: 
        assert set(state) == {"q"}
        agent.networks()["q"].load_state_dict(state["q"])

    # The reinitialized-agent reference reinitializes the agent with a new seed at every 
    # switch so the checkpoints of later tasks must not share task 0's 
    # first-layer weights
    if reinit: 
        key = next(k for k in states[0]["q"] if k.endswith("weight"))
        assert not torch.equal(states[0]["q"][key], states[1]["q"][key])
        assert not torch.equal(states[0]["q"][key], states[2]["q"][key])

def test_reinit_per_task_validation_and_names():
    """
    Checks that unknown reinit modes are rejected and that each mode gets its
    own run folder. 

    Args: 
        None

    Returns: 
        None
    """
    # An unknown mode is rejected
    with pytest.raises(ValueError): 
        Config(reinit_per_task="test").validate()

    # Continual, network-reinit, and agent-reinit runs never share a folder
    names = {Config(reinit_per_task=m).run_name for m in (None, "network", "agent")}
    assert len(names) == 3

    with pytest.raises(ValueError): 
        Config(eval_episodes=-1).validate()

    with pytest.raises(ValueError):
        Config(swap_prob=1.5).validate()

def test_eval_does_not_change_training(tmp_path): 
    """
    Checks that greedy eval leaves training untouched: a PQN run with eval 
    on logs exactly the same training episodes as the same run with eval off. 

    Args: 
        tmp_path: pytest-provided temporary directory for the run's logs.

    Returns: 
        None
    """
    # The same short run twice, once with eval and once without
    base = dict(algo="pqn", layer_norm=True, n_tasks=2, steps_per_task=200, diag_every=100, 
                log_every=100, diag_states=16, num_envs=2)

    run_on = run(Config(**base, eval_episodes=3, out_dir = str(tmp_path / "on")))
    run_off = run(Config(**base, eval_episodes=0, out_dir = str(tmp_path / "off")))

    # Identical training episodes, so eval did not touch the clock or the agent's RNG
    assert _read(f"{run_on}/episodes.jsonl") == _read(f"{run_off}/episodes.jsonl")

    # Eval records at step 0 and at every diagnostic step, with one return per episode
    evals = _read(f"{run_on}/eval.jsonl")
    assert [e["global_step"] for e in evals] == [0, 100, 200, 300, 400]
    assert all(len(e["returns"]) == 3 and all(1 <= r <= 500 for r in e["returns"]) for e in evals)

    # The boundary snapshot evaluates the task that just finished
    assert [e["task_id"] for e in evals] == [0, 0, 0, 1, 1]

def test_run_writes_provenance_and_run_info(tmp_path):
    """
    Checks that a run records its provenance and timing, and that its config.yaml can 
    still be loaded as a Config (provenance lives in its own file).

    Args: 
        tmp_path: pytest-provided temporary directory for the run's logs. 

    Returns: 
        None
    """
    cfg = Config(algo="random", n_tasks=2, steps_per_task=100, diag_every=50,
                 diag_states=16, out_dir=str(tmp_path))
    run_dir = run(cfg)
    
    # Provenance names a real commit and the package versions
    with open(f"{run_dir}/provenance.yaml") as f: 
        prov = yaml.safe_load(f) 
    assert prov["git_commit"] is not None and len(prov["git_commit"]) == 40
    assert prov["torch"] and prov["gymnasium"] and isinstance(prov["git_dirty"], bool)

    # Timing record written once, at the end
    info = _read(f"{run_dir}/run_info.jsonl")
    assert len(info) == 1 and info[0]["total_steps"] == 200 and info[0]["steps_per_second"] > 0

    # The saved config still round-trips through load_config
    assert load_config(f"{run_dir}/config.yaml") == cfg

    with open(f"{run_dir}/tasks.yaml") as f: 
        assert len(yaml.safe_load(f)["tasks"]) == cfg.n_tasks