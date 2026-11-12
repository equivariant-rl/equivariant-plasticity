"""
Single entry point that the three algorithms use to build networks.

    actor / Q-function:     make_network(kind, sym, output = "action")   -> [B, n_actions]
    V-function (PPO):       make_network(kind, sym, output = "value")    -> [B, 1]

kind = "standard"       plain MLP (use for both the baseline and the augmentation control)
kind = "equivariant"    same MLP, symmetrized (see equivariant.py)

Capacity matching: 
At equal 'hidden', both kinds have identical parameter counts (equivariant uses 2x compute).
For a matched-compute comparison, give the standard network hidden -= round(hidden * sqrt(2))
(2x params and 2x FLOPs for the MLP body).
"""

from __future__ import annotations
from src.envs.symmetry import Symmetry
from .equivariant import SymmetrizedNet
from .mlp import MLP

def make_network(kind: str, symmetry: Symmetry, output: str = "action", hidden: int = 64,
                 n_layers: int = 2, activation: str = "relu", layer_norm: bool = False):
    """
    Function to instantiate either standard MLP baseline networks or symmetry-aware equivariant
    networks for reinforcement learning algorithms.

    Args:
        kind (str): Architecture type ('standard' or 'equivariant').
        symmetry (Symmetry): Z2 symmetry definitions for observation and action spaces.
        output (str): Output head type ('action' for policy/Q-values, 'value' for state-values).
        hidden (int): Hidden unit dimension per layer (default: 64).
        n_layers (int): Number of hidden layers in the base MLP (default: 2).
        activation (str): Activation function name ('relu', 'tanh', 'gelu').
        layer_norm (bool): Whether to aply LayerNorm after linear layers (default: False).

    Returns: 
        nn.Module: Instantiated neural network module (MLP or SymmetrizedNet).
    """
    # Validate that the requested output head type is supported.
    if output not in ("action", "value"):
        raise ValueError(f"unknown output '{output}'")

    # Determine output dimensionality based on whether the network predicts actions 
    # or a state value 
    out_dim = symmetry.n_actions if output == "action" else 1

    # Instantiate the underlying base MLP using observation dimensions and output 
    # specs
    base = MLP(symmetry.obs_dim, out_dim, hidden, n_layers, activation, layer_norm)

    # Return standard MLP if requested
    if kind == "standard":
        return base

    # Return symmetrized wrapper around the base MLP if equivariant architecture is specified
    if kind == "equivariant":
        return SymmetrizedNet(base, symmetry, output)

    # Raise an error if an unknown network kind is passed
    raise ValueError(f"unknown network kind: '{kind}'")

def count_params(model) -> int:
    """
    Counts the total number of trainable parameters in a PyTorch model.

    Args: 
        model (nn.Module): The neural network module to inspect.

    Returns:
        int: total count of trainable parameters.
    """
    # Sum up the element count across all model parameters
    return sum(p.numel() for p in model.parameters())