"""
Unit tests for neural network architectures (Standard MLP and Symmetrized Equivariant Net).

This test suite verifies mathematical equivariance for action heads, invariance for value heads,
parameter count parity between architectures, correct handling of hidden activation batch sizes
(including concatenated [s; R(s)] views for equivariant networks), and proper gradient flow
across all parameters.
"""

import pytest
import torch
from src.envs import SYMMETRIES
from src.networks import count_params, make_network

ENV_IDS = ["CartPole-v1", "Acrobot-v1"]

@pytest.mark.parametrize("env_id", ENV_IDS)
@pytest.mark.parametrize("layer_norm", [False, True])
def test_action_head_is_equivariant(env_id, layer_norm):
    """
    Validates that action heads in equivariant networks satisfy the group equivariance property:
    f(R(s)) = P(f(s)) under reflection.

    Args:
        env_id (str): Gymnasium environment identifier.
        layer_norm (bool): whether layer normalization is enabled.

    Returns: 
        None
    """
    # Fix random seed for reproducibility
    torch.manual_seed(0)

    # Retrieve environment symmetry definition and build equivariant action network
    sym = SYMMETRIES[env_id]
    net = make_network("equivariant", sym, "action", layer_norm=layer_norm)

    # Generate random batch of observation vectors
    x = torch.randn(32, sym.obs_dim) 

    # Assert that network output on reflected states matches the permuted output
    # of original states
    torch.testing.assert_close(
        net(sym.reflect_obs(x)), 
        sym.permute_action_dim(net(x)),
        atol=1e-5, 
        rtol=1e-5
    )

@pytest.mark.parametrize("env_id", ENV_IDS)
def test_value_head_is_invariant(env_id):
    """
    Validates that value heads in equivariant networks satisfy reflection invariance: 
    V(R(s)) = V(s).

    Args: 
        env_id (str): Gymnasium environment identifier.

    Returns: 
        None
    """
    # Fix random seed
    torch.manual_seed(0)

    # Retrieve symmetry definition and build equivariant value network
    sym = SYMMETRIES[env_id]
    net = make_network("equivariant", sym, "value")

    # Generate random observation batch
    x = torch.randn(32, sym.obs_dim)

    # Assert that values predicted for reflected observations equal values for
    # original observations
    torch.testing.assert_close(
        net(sym.reflect_obs(x)), 
        net(x), 
        atol=1e-5, 
        rtol=1e-5
    )

@pytest.mark.parametrize("env_id", ENV_IDS)
def test_standard_net_is_not_equivariant(env_id):
    """
    Verifies that standard (non-equivariant) MLPs do not inherently satisfy exact symmetry 
    equivariance across random initializations.

    Args: 
        env_id (Str): Gymnasium environment identifier.

    Returns: 
        None
    """
    # Fix random seed
    torch.manual_seed(0)

    # Build standard baseline MLP network
    sym = SYMMETRIES[env_id]
    net = make_network("standard", sym, "action")

    # Generate random observation batch
    x = torch.randn(32, sym.obs_dim) 

    # Assert that standard MLP outputs fail exact equivariance matching
    assert not torch.allclose(
        net(sym.reflect_obs(x)), 
        sym.permute_action_dim(net(x)), 
        atol=1e-3
    )

@pytest.mark.parametrize("env_id", ENV_IDS)
@pytest.mark.parametrize("output", ["action", "value"])
def test_same_parameter_count(env_id, output):
    """
    Checks that stadard MLPs and equivariant networks have identical trainable parameter
    coutns when configured with equal hidden dimensions. 

    Args: 
        env_id (str): Gymnasium environment identifier.
        output (str): Network output head type ('action' or 'value').

    Returns: 
        None
    """
    sym = SYMMETRIES[env_id]

    # Instantiate standard and equivariant networks with matching hidden sizes
    std = make_network("standard", sym, output, hidden = 16, n_layers = 2)
    eq = make_network("equivariant", sym, output, hidden = 16, n_layers = 2)

    # Parameter counts must be identical between standard and symmetrized wrapper bases
    assert count_params(std) == count_params(eq)

def test_output_shapes_and_activation_batches():
    """
    Tests that network output shapes, hidden activation returns, and concatenated 
    batch dimensions ([s; R(s)]) conform to expected structural constraints.

    Args: 
        None
    
    Returns: 
        None
    """
    sym = SYMMETRIES["Acrobot-v1"]
    x = torch.randn(8, sym.obs_dim) 

    # Test standard MLP output shapes and standard activation batch size (Batch B)
    std = make_network("standard", sym, "action", hidden = 16, n_layers = 2)
    y, acts = std(x, return_acts = True)
    assert y.shape == (8, sym.n_actions) 
    assert len(acts) == 2 and acts[0].shape == (8, 16)

    # Test equivariant network activation batch expansion ([s; R(s)] -> 2B rows for diagnostics)
    eq = make_network("equivariant", sym, "action", hidden = 16, n_layers = 2)
    y, acts = eq(x, return_acts = True)
    assert y.shape == (8, sym.n_actions)
    assert len(acts) == 2 and acts[0].shape == (16, 16)     # [s; R s] -> 2B rows (2 * 8 = 16)

    # Test value network output dimensions
    v = make_network("equivariant", sym, "value")
    assert v(x).shape == (8, 1)

@pytest.mark.parametrize("kind", ["standard", "equivariant"])
def test_gradients_flow(kind):
    """
    Verifies that backward passes successfully compute gradients for all trainable parameters
    across both standard and equivariant network architectures.

    Args: 
        kind (str): Network architecture type ('standard' or 'equivariant').

    Returns: 
        None
    """
    sym = SYMMETRIES["CartPole-v1"]
    net = make_network(kind, sym, "action")

    # Run forward pass, sum outputs, and trigger backpropagation
    net(torch.randn(16, sym.obs_dim)).sum().backward()

    # Ensure every single parameter in the network has a non-null gradient attached
    assert all(p.grad is not None for p in net.parameters())