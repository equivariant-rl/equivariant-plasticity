"""
Tests for ReDo: it must reset only dormant neurons, clear optimizer state, 
keep equivariance, and run in the runner.
"""
import json
import torch

from src.config import Config
from src.envs import SYMMETRIES
from src.interventions import dormant_mask, redo
from src.networks import make_network
from src.runner import run

def _kill_first_three_neurons(net): 
    """
    Forces neurons 0-2 of the first hidden layer to be permanently dormant: 
    zero incoming weights and a negative bias make ReLU output exactly 0 for 
    every input.

    Args: 
        net: A plain MLP.

    Returns: 
        None
    """
    # Disable autograd tracking while directly mutating weights and biases for
    # test setup
    with torch.no_grad():
        # Zero incoming weights for units 0..2 in the first hidden Linear layer
        net.blocks[0][0].weight[:3] = 0.0

        # Negative bias keeps pre-activations below zero even before ReLU
        net.blocks[0][0].bias[:3] = -1.0

def test_redo_resets_only_dormant_neurons():
    """
    Checks that ReDo re-initializes incoming weights of dormant neurons only, 
    leaves incoming weights untouched, and zeros the outgoing weights of every
    reset neuron.

    Args: 
        None

    Returns: 
        None
    """
    # Fix RNG seed so network initialization and sampled observations are 
    # deterministic
    torch.manual_seed(0)
    sym = SYMMETRIES["CartPole-v1"]
    net = make_network("standard", sym, "action", hidden=16, n_layers=2)

    # Force a known subset of neurons in layer 0 to start dormant
    _kill_first_three_neurons(net)
    obs = torch.randn(128, sym.obs_dim)

    # Compute ground-truth dormant mask on layer-0 activations; must include
    # neurons 0..2
    _, acts = net(obs, return_acts=True)
    mask = dormant_mask(acts[0], 0.025)
    assert mask[:3].all()

    # Snapshot incoming weights before running ReDo so we can verify selective 
    # updates 
    before = net.blocks[0][0].weight.detach().clone()
    stats = redo(net, obs, [], tau=0.025)
    after = net.blocks[0][0].weight.detach()

    # Report reset count for layer 0 should match the number of masked neurons
    assert stats["layer0"] == int(mask.sum())
    # Dormant rows should receive new weights, while active rows remain unchanged
    assert not torch.equal(after[mask], before[mask])
    assert torch.equal(after[~mask], before[~mask])
    # Outgoing connections (columns in layer 1's Linear weight) from dormant units
    # must zeroed
    assert torch.all(net.blocks[1][0].weight[:, mask] == 0)

def test_redo_resets_optimizer_state():
    """
    Checks that Adam's moment estimates are zeroed for reset neurons and kept
    for the rest. 

    Args: 
        None

    Returns: 
        None
    """
    # Fix RNG seed for reproducible weights, observations, and optimizer state
    torch.manual_seed(0) 
    sym = SYMMETRIES["CartPole-v1"]
    net = make_network("standard", sym, "action", hidden=16, n_layers=2)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    obs = torch.randn(128, sym.obs_dim) 

    # Run a dummy forward/backward/step pass so Adam populates non-zero moment tensors
    net(obs).pow(2).sum().backward()
    opt.step()

    # Kill neurons 0..2 after initial optimization and recompute the dormant mask
    _kill_first_three_neurons(net) 
    _, acts = net(obs, return_acts=True)
    mask = dormant_mask(acts[0], 0.025)

    # Clone Adam's first-moment estimate (`exp_avg`) prior to ReDo to compare 
    # post-reset values
    w = net.blocks[0][0].weight
    before = opt.state[w]["exp_avg"].clone()
    redo(net, obs, [opt], tau=0.025)
    after = opt.state[w]["exp_avg"]

    # Dormant neurons should have zeroed momentum; active neurons should retain 
    # prior momentum
    assert torch.all(after[mask] == 0)
    assert torch.equal(after[~mask], before[~mask])

def test_redo_preserves_equivariance():
    """
    Checks that ReDo on a symmetrized network still leaves it exactly equivariant, 
    since the reset happens in the shared base network. 

    Args: 
        None

    Returns: 
        None
    """
    # Fix RNG seed for deterministic equivariant network setup and test inputs
    torch.manual_seed(0) 
    
    sym = SYMMETRIES["CartPole-v1"]
    net = make_network("equivariant", sym, "action", hidden = 16, n_layers = 2)

    # Kill neurons in the underlying shared base network (`net.base`), not the
    # outer wrapper
    _kill_first_three_neurons(net.base) 
    obs = torch.randn(128, sym.obs_dim)

    # Apply ReDo and confirm at least the three forced-dorman tunits in layer 0 
    # were reset
    stats = redo(net, obs, [], tau=0.025) 
    assert stats["layer0"] >= 3

    # Verify equivariance: reflecting the input should permute the action outputs 
    # equivalently
    x = torch.randn(32, sym.obs_dim)
    torch.testing.assert_close(net(sym.reflect_obs(x)), sym.permute_action_dim(net(x)),
                               atol=1e-5, rtol=1e-5)

def test_runner_applies_redo_on_schedule(tmp_path):
    """
    Runs a quick experiment with ReDo enabled and checks that intervention records
    are logged every intervention_every steps.

    Args: 
        tmp_path: pytest-provided temporary directory for the run's logs.

    Returns: 
        None
    """
    # Configure a short multi-task run (2 tasks * 200 steps = 400 total steps) with 
    # ReDo every 100 steps
    cfg = Config(algo="random", network="equivariant", n_tasks=2, steps_per_task=200,
                 diag_every=100, log_every=100, diag_states=32, num_envs=2,
                 intervention="redo", intervention_every=100, out_dir=str(tmp_path))
    run_dir = run(cfg)

    # Read logged JSONL intervention events from the temporary output directory
    with open(f"{run_dir}/intervention.jsonl") as f: 
        recs = [json.loads(line) for line in f]

    # Confirm ReDo triggered at each 100-step interval and recorded expected summary
    # fields
    assert [r["global_step"] for r in recs] == [100, 200, 300, 400]
    assert all("redo/total" in r and r["net"] == "q" for r in recs)