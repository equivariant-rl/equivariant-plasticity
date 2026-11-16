"""
Shared helpers.
"""
import random 
import numpy as np
import torch

def set_seed(seed: int):
    """
    Seeds Python, NumPy, and PyTorch random number generators so a run is repeatable.

    Args: 
        seed(int): the seed value to use for all three generators.

    Returns: 
        None
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)