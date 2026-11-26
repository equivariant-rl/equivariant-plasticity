"""
Tests for the plasticity diagnostics, using matrices that we know the answer for.
"""

import torch 
from src.diagnostics import compute_diagnostics, dormant_fraction, erank, srank, weight_norm
from src.envs import SYMMETRIES
from src.networks import make_network

def test_dormant_fraction_counts_dead_columns():
    """
    Checks that neurons with zero activation are counted as dormant. 
    Three of ten columns are zeroes, so the fraction must be 0.3.

    Args: 
        None

    Returns: 
        None
    """
    # Create a random feature matrix of shape [100, 10] with positive values
    h = torch.rand(100, 10) + 0.5       # all neurons active

    # Simulate dead/dormant neurons by forcing the first 3 columns to be entirely zero
    h[:, :3] = 0.0                      # let's make 3 of 10 neurons never fire

    # Assert that the computed dormant fraction equals 3/10 (0.3) within tolerance
    assert abs(dormant_fraction(h) - 0.3) < 1e-6

def test_dormant_fraction_all_zero():
    """
    Checks that a layer with no activity at all reports every neuron as dormant.

    Args: 
        None

    Returns: 
        None
    """
    # An all-zero matrix should result in a dormant fraction of 1.0 (100% dormant)
    assert dormant_fraction(torch.zeros(20, 8)) == 1.0

def test_rank_metrics_on_known_matrices():
    """
    Checks both rank metrics on a rank-one matrix (rank 1) and
    and identity matrix (flat spectrum, rank equal to its size).

    Args: 
        None

    Returns: 
        None
    """
    # Every row is a multiple of the same vector, so exactly one nonzero singular value
    rank1 = torch.ones(50, 1) @ torch.randn(1, 10)

    # Assert that both srank and erank should correctly evaluate to 1 for a rank-1 matrix
    assert srank(rank1) == 1
    assert abs(erank(rank1) - 1.0) < 1e-3

    # Identity has 10 equal singular values, so both metrics should report 10
    eye = torch.eye(10) 

    # Both srank and erank should evaluate to the matrix dimension (i.e. 10)
    assert srank(eye) == 10
    assert abs(erank(eye) - 10.0) < 1e-3

def test_weight_norm_known_value():
    """
    Checks the global weight norm on a parameter vector [3, 4], whose norm is 5.

    Args: 
        None

    Returns: 
        None
    """
    # Initialize a mock PyTorch module to hold parameters
    m = torch.nn.Module()

    # Assign a parameter tensor with values [3.0, 4.0] 
    # Euclidean norm = sqrt(3^2 + 4^2) = 5.0
    m.w = torch.nn.Parameter(torch.tensor([3.0, 4.0]))

    # Assert that the computed weight norm matches the expected value of 5.0
    assert abs(weight_norm(m) - 5.0) < 1e-6

def test_compute_diagnostics_both_kinds():
    """
    Checks that compute_diagnostics works on standard and equivariant networks, 
    returns all expected keys with approprite ranges, and restores the network's
    training mode.

    Args: 
        None

    Returns: 
        None 
    """
    # get the environment symmetry settings for CartPole
    sym = SYMMETRIES["CartPole-v1"]

    # Generate a dummy observation batch tensor of shape [64, obs_dim]
    x = torch.randn(64, sym.obs_dim) 

    # Test diagnostics across both network architectures
    for kind in ("standard", "equivariant"):
        # Instantiate the network with a hidden layer width of 32
        net = make_network(kind, sym, "action", hidden = 32, n_layers = 2) 

        # Run the diagnostics forward pass
        d = compute_diagnostics(net, x) 

        # Check that all expected diagnostic keys are present in the returned dictionary
        for key in ("dormant/layer0", "dormant/layer1", "dormant/mean", "srank", "erank", "weight_norm"):
            assert key in d

        # Assert that the mean dormant fraction stays within valid probability bounds [0.0, 1.0]
        assert 0.0 <= d["dormant/mean"] <= 1.0

        # Assert that the effective rank is bounded between 1 and the hidden layer width (32)
        assert 1 <= d["srank"] <= 32    # cannot exceed the hidden width

        # Assert train/eval state of the network was restored after diagnostics
        assert net.training             