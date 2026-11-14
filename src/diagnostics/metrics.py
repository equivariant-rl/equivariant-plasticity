"""
Plasticity diagnostics. 

All of the following plasticity diagostics take hidden actions from net(x, return_acts = True).
So, for equivariant networks, they automatically cover both s and R s (2B rows).

    dormant_fraction: ReDo score (Sokar et al. 2023). A neuron is dormant if its mean |activation|,
        normalized by the layer average, is <= tau.
    srank: implicity effective rank (Kumar et al. 2021); smallest k whose top-k singular values
        hold >= (1 - delta) of the total.
    erank: entropy-based effective rank (Roy & Vetterli 2007).
    weight_norm: global L2 norm of all parameters.
"""

from __future__ import annotations
import torch

def dormant_fraction(h: torch.Tensor, tau: float = 0.025) -> float: 
    """
    Computes the fraction of dormant neurons in one layer. 
    A neuron is dormant when its mean absolute activation, divided by the layer-wide averagem is 
    at most tau.

    Args: 
        h (torch.Tensor): post-activation outputs of one layer, shape [N, H].
        tau (float): dormanacy threshold on the normalized activation score.

    Returns: 
        float: fraction of the H neurons that are dormant, in [0, 1].
    """
    # Mean absolute activation of each neuron over the N samples -> shape [H]
    score = h.abs().mean(dim = 0) 

    # Normalize by the layer average so the score is scale-free
    # epsilon avoids 0/0 for dead layers
    score = score / (score.mean() + 1e-8)

    # Count neurons at or below the threshold and convert to a fraction 
    return (score <= tau).float().mean().item()

def srank(features: torch.Tensor, delta: float = 0.01) -> int: 
    """
    Computes the implicit effective rank.

    Effective rank: the smallest number of singular values whose sum reaches (1 - detla) 
    of the total singular-value sum. 

    Args: 
        features (torch.Tensor): Feature matrix, shape [N, H].
            N: the number of samples (or batch size); represents the number of rows or 
            individual data points in your feature matrix.
            H: hidden dimension (or feature dimension / embedding size); represents the
            number of columns, features, or attributes that describe each sample.
        delta (float): tolerated fraction of singular-value mass that can be ignored.

    Returns: 
        int: effective rank (between 1 and min (N, H)).
    """
    # Singular values come back sorted in descending order
    s = torch.linalg.svdvals(features.float())

    # Running share of the total singular-value mass
    # Clamp avoids dividing by zero
    cumulative_sum = torch.cumsum(s, dim = 0) / s.sum().clamp_min(1e-12)

    # Return the number of entries that are still below the target share, 
    # add 1 to include the crossing value
    return int((cumulative_sum < 1 - delta).sum().item()) + 1

def erank(features: torch.Tensor) -> float: 
    """
    Computes the entropy-based effective rank, exp of the Shannon entropy of the 
    normalized singular values.
        - 1 for a rank-one matrix.
        - H for a flat spectrum.

    Args: 
        features (torch.Tewnsor): feature matrix, shape [N, H].

    Returns: 
        float: effective rank as a real number.
    """
    s = torch.linalg.svdvals(features.float())

    # Turn singular values into a probability distribution 
    p = s / s.sum().clamp_min(1e-12)

    # Drop exact zeros 
    # (because 0 * log(0) is undefined)
    p = p[p > 0]

    # Return the numebr of equally weighted directions (exp(entropy))
    return torch.exp(-(p * p.log()).sum()).item()

def weight_norm(model: torch.nn.Module) -> float: 
    """
    Computes the global L2 norm over every parameter of a model. 
    This metric is used for weight growth during continual training. 

    Args: 
        model (torch.nn.Module): any PyTorch module.

    Returns: 
        float: square root of the sum of squared parameter entries.
    """
    # detach(): so we don't build an autograd graph 
    # Returns the global L2 (Euclidean) norm across all flattened model parameters. 
    # This is sqrt(sum(p_i^2)) for all individual paramter elements p_i in model.parameters().
    return torch.sqrt(sum((p.detach() ** 2).sum() for p in model.parameters())).item()

@torch.no_grad()
def compute_diagnostics(net, obs: torch.Tensor, tau: float = 0.025, delta: float = 0.01) -> dict: 
    """
    Runs one forward pass and gathers every plasticity diagnostic into a flat
    dict of floats that the logger can write directly. The network is restored
    to its previous train/eval mode afterwards.

    Args: 
        net: network supporting net(x, return_acts=True) -> (output, list of hidden activations).
        obs (torch.Tensor): fixed reference observations, shape [B, obs_dim], float32.
        tau (float): dormancy threshold passed to dormant_fraction. 
        delta(float): tolerance passed to srank.

    Returns: 
        dict: Keys dormant/layer{i}, dormant/mean, srank, erank, weight_norm.
    """
    # Save the current training / evaluation state of the network
    was_training = net.training

    # Switch the entwork to evaluation mode
    # This disables dropout and fixes batchnorm stats
    net.eval() 

    # Forward pass to collect hidden activations from each layer
    _, acts = net(obs, return_acts = True)  # acts: one [N, H] tensor per hidden layer

    # Restore the network to its original training/evaluation state
    net.train(was_training) 

    out = {}
    # Dormant fraction for each hidden layer, then their average
    dormant = [dormant_fraction(h, tau) for h in acts]
    for i, d in enumerate(dormant): 
        out[f"dormant/layer{i}"] = d
    out["dormant/mean"] = sum(dormant) / len(dormant)

    # Rank metrics use the last hidden layer
    out["srank"] = float(srank(acts[-1], delta))
    out["erank"] = erank(acts[-1])
    out["weight_norm"] = weight_norm(net) 

    # Return the dictionary containing all calculated diagnostics
    return out