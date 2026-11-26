"""
Plasticity interventions applied by the runner during training. 

ReDo (Sokar et al., 2023): periodically find dormant neurons (same definition 
as the diagnostics: normalized mean |activation| <= tau), re-initialize their
incoming weights, zero their outgoing weights, and reset their optimizer state.

Works on plain MLPs and on SymmetrizedNet (weights live in .base and are shared
across both reflected views, so a reset neuron is reset for both, and 
equivariance is preserved).
"""

from __future__ import annotations

import torch
import torch.nn as nn

def dormant_mask(h: torch.Tensor, tau: float = 0.025) -> torch.Tensor:
    """
    Return a boolean mask of dormant neurons in a layer.

    A neuron is marked dormant if its mean absolute activation-normalized by
    the layer-wide mean absolute activation is less than or equal to tau.

    Args: 
        h (torch.Tensor): layer post-activations of shape [N, H], where N is
            the sample/token count and H is the hidden dimension.
        tau (float): normalized activation threshold for dormancy.

    Returns: 
        torch.Tensor: boolean tensor of shape [H] with True for dormant neurons.
    """
    # Compute mean activation magnitude per neuron across all N samples -> [H}]
    score = h.abs().mean(dim=0) 

    # Scale relative to the layer mean; add a small epsilon to prevent division 
    # by zero
    score = score / (score.mean() + 1e-8)

    # Flag neurons falling at or below the relative activity threshold
    return score <= tau

def _zero_optimizer_state(optimizers, param: torch.Tensor, index: tuple):
    """
    Zero out a slice of every optimizer's per-parameter state (such as Adam 
    first/second moments or SGD momentum) so reinitialized weights do not 
    carry stale optimization history.

    Args: 
        optimizers: Iterable of PyTorch optimizers.
        param (torch.Tensor): parameter tensor whose state slice is being
            reset.
        index (tuple): Typle indexing the slice to clear, e.g. `(idx,)` for rows
            or `(slice(None), idx)` for columns.

    Returns: 
        None
    """
    for opt in optimizers: 
        # Use .get() rather than [] so uninitialized params are not inserted into opt.state
        state = opt.state.get(param)
        if not state: 
            continue
    
        for v in state.values(): 
            # Target only full-shape state tensors (e.g., exp_avg, exp_avg_sq, momentum_buffer);
            # skip scalars like "step" or non-tensor metadata
            if torch.is_tensor(v) and v.shape == param.shape: 
                # Zero in-place so the optimizer continues tracking the same tensor object
                v[index] = 0

@torch.no_grad()
def redo(net, obs: torch.Tensor, optimizers=(), tau: float = 0.025) -> dict: 
    """
    Apply ReDo (Recycle and Dormant Neuron) reset to a network. 

    Detects dormant neurons from a single forward pass on `obs`, reinitializes their
    incoming parameters and LayerNorm affine parameters, zeroes their outgoing 
    weights, and clears the corresponding optimizer state entries.

    Args: 
        net: Network supporting `net(x, return_acts=True)` (plain MLP or a wrapper
            like `SymmetrizedNet` exposing `.base`).
        obs (torch.Tensor): batch of observations of shape `[B, obs_dim]`.
        optimizers: Iterable of optimizers whose parameter state should be 
            cleared for reset weights. 
        tau (float): dormancy threshold passed to `dormant_mask`.

    Returns: 
        dict: Reset neuron counts per hidden layer (`"layer0"`, `"layer1"`, ...)
            plus `"total"` across all layers.
    """
    # Unwrap symmetrized/wrapper modules so blocks and output head can be updated
    # directly
    mlp = net.base if hasattr(net, "base") else net

    # Switch to eval mode (e.g., disabling dropout) for a clean activation snapshot,
    # then restore
    # Save current training/eval flag so we can restore exact mode after measuring
    # activations
    was_training = net.training
    # Switch to eval mode to disable stochastic layers (like Dropout) during measuremnt
    net.eval()
    # Run a single forward pass and capture intermediate post-activations per layer
    _, acts = net(obs, return_acts = True)

    # Restore the network to whatever mode it was in before (train or eval), so
    # measuring dormancy never changes how the network behaves during training
    net.train(was_training) 

    # Total number of hidden blocks inthe underlying MLP
    n_layers = len(mlp.blocks)
    # Collect 1D index tensors of dormant neurons per layer from the shared forward pass
    dormant = [dormant_mask(h, tau).nonzero(as_tuple=True)[0] for h in acts]
    # Record how many dormant neurons were found in each layer ("layer0", "layer1", ...)
    stats = {f"layer{i}": int(idx.numel()) for i, idx in enumerate(dormant)}

    # Pass 1: reinitialize incoming weights, bias, and LayerNorm parameters for dormant
    # units 
    # Iterate through each layer's dormant neuron indices `idx` to clear their 
    # outgoing links
    for i, idx in enumerate(dormant):
        # Skip layers with no dormant neurons
        if idx.numel() == 0:
            continue
        # Get the i-th sequential block (typically [Linear, optional LayerNorm, activation])
        block = mlp.blocks[i]

        # Each block starts with a linear layer followed by optional LayerNorm and activatio 
        lin = block[0]

        # Construct a temporary Linear layer to reuse PyTorch's default weight/bias init
        fresh = nn.Linear(lin.in_features, lin.out_features).to(lin.weight.device)
        # Copy freshly initialized rows `idx` into the target Linear weights and biases
        lin.weight[idx] = fresh.weight[idx]
        lin.bias[idx] = fresh.bias[idx]
        # Clear stale optimizer moments/buffers for the newly reset weight rows
        _zero_optimizer_state(optimizers, lin.weight, (idx,))
        # Clear stale optimizer moments/buffers for the newly reset bias entries
        _zero_optimizer_state(optimizers, lin.bias, (idx,))

        # Look at submodules inside the block in case normalization sits between 
        # Linear and activation
        for m in block: 
            if isinstance(m, nn.LayerNorm):
                # Reset per-feature scale and shift to identity defaults
                m.weight[idx] = 1.0
                m.bias[idx] = 0.0
                # Clear optimizer state for LayerNorm scale and shift on reset indices
                _zero_optimizer_state(optimizers, m.weight, (idx,))
                _zero_optimizer_state(optimizers, m.bias, (idx,))

    # Pass 2: zero outgoing weights after Pass 1 so newly reinitialized downstream 
    # units do not immediately pull signal from dormant upstream units
    for i, idx in enumerate(dormant): 
        # Nothing to zero out downstream if layer `i` had zero dormant neurons
        if idx.numel() == 0: 
            continue

        # Outgoing weights live in the next hidden block's Linear layer, or `mlp.out`
        # on the last block
        nxt = mlp.blocks[i + 1][0] if i + 1 < n_layers else mlp.out

        # Zero column `idx` (inputs coming from dormant neurons in layer `i`)
        nxt.weight[:, idx] = 0.0
        # Clear optimizer state along column `idx` (incoming connections to downstream units)
        _zero_optimizer_state(optimizers, nxt.weight, (slice(None), idx))

    # Aggregate total reset count across all layers before returning summary stats
    stats["total"] = sum(int(idx.numel()) for idx in dormant)

    # Return per-layer counts plus the aggregated `"total"` count
    return stats