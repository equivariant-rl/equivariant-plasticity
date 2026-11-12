"""
Standard MLP used both as the baseline network and as the base of the equivariant one.

forward(x, return_acts=True) also returns the post-activation output of every hidden layer
(list of [batch, hidden] tensor), which the diagnostics module consumes.
"""
from __future__ import annotations
import torch.nn as nn

# Mapping of string identifiers to their respective PyTorch activation classes
_ACTIVATIONS = {
    "relu": nn.ReLU, 
    "tanh": nn.Tanh, 
    "gelu": nn.GELU
}

class MLP(nn.Module):
    """
    Multi-Layer Perceptron architecture designed to support standard baselines and 
    output hidden layer activations for plasticity diagnostics.
    """
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 64, n_layers: int = 2, 
                 activation: str = "relu", layer_norm: bool = False):
        """
        Initializes the MLP with specified input/output dimensions, hidden layer sizing,
        depth, activation function, and optional layer normalization. 

        Args: 
            in_dim (int): Dimensionality of the input feature space.
            out_dim (int): Dimensionality of the output layer.
            hidden (int): Number of hidden units per layer (default: 64).
            n_layers (int): Number of hidden layers in the network (default: 2).
            activation (str): Activation function name ('relu', 'tanh', 'gelu').
            layer_norm (bool): Whether to apply LayerNorm after linear layers (default: False).

        Returns: 
            None
        """
        super().__init__()

        # List to store sequential hidden blocks
        blocks = []
        d = in_dim

        # Construct hidden layers sequentially based on depth configuration
        for _ in range(n_layers): 
            # Build base linear projection layer
            layers = [nn.Linear(d, hidden)]

            # Conditionally insert layer normalization if enabled
            if layer_norm: 
                layers.append(nn.LayerNorm(hidden))

            # Append selected non-linear activation function
            layers.append(_ACTIVATIONS[activation]())

            # Package layers into a sequential block and add to network blocks
            blocks.append(nn.Sequential(*layers))
            d = hidden

        # Store hidden blocks as a PyTorch ModuleList and define final output linear layer
        self.blocks = nn.ModuleList(blocks)
        self.out = nn.Linear(d, out_dim)

    def forward(self, x, return_acts: bool = False):
        """
        Performs a forward pass through the network, optionally collecting and returning 
        post-activation outputs from all hidden layers for diagnostic analysis. 

        Args: 
            x (torch.Tensor): input feature tensor of shape [batch, in_dim].
            return_acts (bool): If True, returns a tuple of (output, hidden_activations).
                                If False, returns only the final output tensor.

        Returns: 
            torch.Tensor or tuple: Network output tensor, or a tuple of (output, list_of_activation_tensors).
        """
        # List to hold post-activation tensors for each hidden layer if requested
        acts = []

        # Iterate through each sequential block, updating state and caching activations
        for block in self.blocks: 
            x = block(x)
            acts.append(x) 

        # Compute final linear output layer mapping from last hidden features
        y = self.out(x) 

        # Return output alongside hidden activations or output alone depending on flag
        return (y, acts) if return_acts else y