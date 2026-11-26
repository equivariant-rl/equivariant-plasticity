"""
Exactly Z2-equivariant networks by symmetrization (group averaging).

Given any base network f and the reflection R on observations, P on actions: 
    output = "action" (logits, Q-values):       out(s) = 0.5 * (f(s) + P f(R s))        => out(R s) = P out(s)
    output = "value" (V-function):              out(s) = 0.5 * (f(s) + f(R s))          => out(R s) = out(s)

Properties: 
- Same parameter count as the base MLP, 2x forward compute
- Works for any Symmetry (any number of actions) with no per-env code
- Hidden activations are returned for BOTH s and R s (batch is [s; R s], size 2B), so diagnostics
    (dormant neurons, rank) cover both views.
"""

from __future__ import annotations
import torch 
import torch.nn as nn
from src.envs.symmetry import Symmetry

class SymmetrizedNet(nn.Module):
    """
    Wraps any base neural network to enforce Z2 reflection symmetry through group averaging
    (symmetrization over the identity and reflection group elements).
    """
    def __init__(self, base: nn.Module, symmetry: Symmetry, output: str):
        """
        Initializes the SymmetrizedNet with a base module, a symmetry specification, and an
        output type ('action' or 'value').

        Args: 
            base (nn.Module): the underlying neural network (e.g., an MLP).
            symmetry (Symmetry): Z2 symmetry rules governing observation signs and action 
                permutations.
            output (str): type of network output ('action' for policy/Q-values, 'value' for state-values).

        Returns: 
            None
        """
        super().__init__()

        # Validate that the requested output symmetry type is recognized
        assert output in ("action", "value"), "output must be 'action' or 'value'"

        # Store references to base network, symmetry definitions, and output mode
        self.base = base
        self.symmetry = symmetry 
        self.output = output

    def forward(self, x, return_acts: bool = False):
        """
        Performs an equivariant forward pass by evaluating both original observations
        and their reflected counterparts, then averaging their projections.

        Args:
            x (torch.Tensor): input observation tensor of shape [B, obs_dim].
            return_acts (bool): if True, returns combined hidden activations for both 
                original and reflected inputs (batch size 2B).

        Returns: 
            torch.Tensor or tuple: Symmetrized output tensor, or tuple of (output, hidden_activations).
        """
        # Capture batch size B from the input observation tensor
        b = x.shape[0]

        # Construct a concatenated batch containing both original states (s) and 
        # reflected states (R(s)). 
        # Resulting tensor shape: [2B, obs_dim]
        both = torch.cat([x, self.symmetry.reflect_obs(x)], dim = 0)    # [2B, obs_dim]

        # Pass the combined batch through the base network, requesting hidden activations
        y, acts = self.base(both, return_acts = True)

        # Split network outputs back into original (y_s) and reflected (y_r) halves
        y_s, y_r = y[:b], y[b:]

        # If output corresponds to action logits or Q-values, permute action dimensions
        # to properly align with the reflected action space
        if self.output == "action":
            y_r = self.symmetry.permute_action_dim(y_r)

        # Compute group average (symmetrized output): 0.5 * (f(s) + transformed_f(R(s)))
        out = 0.5 * (y_s + y_r) 

        # Return symmetrized output alone or paired with hidden activations across both views
        return (out, acts) if return_acts else out