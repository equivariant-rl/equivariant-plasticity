"""
Z2 reflection symmetries, described as data.

This module defines the Symmetry dataclass for encoding task-specific reflection symmetries
(observation signs, action permutations) and provides standard symmetry specifications for benchmark
environments like CartPole-v1 and Acrobot-v1.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch 

@dataclass(frozen = True)
class Symmetry:
    """
    Encodes Z2 reflection symmetry mappings for environment observations and actions.
    """
    name: str
    obs_sign: tuple
    action_perm: tuple

    def __post_init__(self):
        """
        Validates that observation sign scaling factors are valid (+/-1) and that
        action permutations form a valid involutive reflection (p(p(a)) = a).

        Args: 
            None
        
        Returns: 
            None
        """
        # Ensure every observation sign factor is either -1 or 1
        assert all(s in (-1, 1) for s in self.obs_sign), "obs_sign must be +/-1"

        # Ensure that applying the action permutation twice returns the original action
        p = self.action_perm
        assert all(p[p[a]] == a for a in range(len(p))), "reflection must be an involution"

    @property
    def obs_dim(self) -> int: 
        """
        Returns the dimensionality of the observation space based on the sign tuple.

        Args: 
            None

        Returns:
            int: Number of dimensions in the observation vector.
        """
        # Observation dimension corresponds to the length of the obs_sign tuple
        return len(self.obs_sign)

    @property
    def n_actions(self) -> int: 
        """
        Returns the total number of discrete actions supporte dby the symmetry mapping.

        Args: 
            None

        Returns: 
            int: Total number of discrete actions.
        """
        # Action space size correspondsto the length of the action permutation tuple.
        return len(self.action_perm)

    def reflect_obs(self, obs):
        """
        Mirror an observation (or a batch of them, shape [..., obs_dim]).
        
        Args: 
            obs: Observation array or torch Tensor to reflect.

        Returns: 
            np.ndarray or torch.Tensor: Reflected observation vector(s).
        """
        # Handle PyTorch vs. NumPy arrays appropriately for device/type compatibility
        if isinstance(obs, torch.Tensor):
            # Convert obs_sign tuple into a tensor matching input dtype and device
            sign = torch.as_tensor(self.obs_sign, dtype = obs.dtype, device = obs.device)
        else:
            # Convert input to numpy array and sign factors to matching dtype
            obs = np.asarray(obs)
            sign = np.asarray(self.obs_sign, dtype = obs.dtype)

        # Element-wise multiply observation values by their corresponding reflection signs
        return obs * sign

    def reflect_action(self, action): 
        """
        Mirror integer action(s).

        Args: 
            action: Action index or batch of action indices (int, np.ndarray, or torch.Tensor).

        Returns: 
            int, np.ndarray, or torch.Tensor: Reflected action index or indices.
        """
        # Handle PyTorch Tensors for batched action index permutation
        if isinstance(action, torch.Tensor):
            perm = torch.as_tensor(self.action_perm, device = action.device)
            return perm[action]

        # Handle NumPy arrays or scalar integer inputs via array indexing
        return np.asarray(self.action_perm)[np.asarray(action)]

    def permute_action_dim(self, x):
        """
        Reorder the last dim (logits / Q-values): out[..., a] = x[..., perm[a]].

        Args: 
            x: Q-values or logits tensor/array of shape [..., n_actions].

        Returns: 
            np.ndarray or torch.Tensor: Permuted action values matching reflection order.
        """
        # Reorder the final action dimension using the action permutation mapping
        return x[..., list(self.action_perm)]

# Dictionary mapping benchmark environment identifier to their corresponding Z2 reflection symmetries
SYMMETRIES = {
    # CarPole-v1: obs = [x, x_dot, theta, theta_dot]; 
    # Actions: 0 = push left, 1 = push right (mirrored under position/velocity/angle negation)
    "CartPole-v1": Symmetry("CartPole-v1", obs_sign = (-1, -1, -1, -1), action_perm = (1, 0)),

    # Acrobot-v1: [cos t1, sin t1, cos t2, sin t2, w1, w2]; 
    # Actions: torque -1, 0, +1 (mirrored across link configurations)
    "Acrobot-v1": Symmetry("Acrobot-v1", obs_sign = (1, -1, 1, -1, -1, -1), action_perm = (2, 1, 0)),
}