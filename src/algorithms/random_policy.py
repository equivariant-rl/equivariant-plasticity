"""
Used to test the pipeline before the algorithms are implemented.
The functions don't do anything, it's just to make sure that the pipeline
executes properly.
"""

import numpy as np
from .base import Algorithm 

class RandomAlgorithm(Algorithm):
    """
    Uniform random policy 
    """

    def __init__(self, cfg, symmetry, seed): 
        """
        Builds the random number generator and one untrained network.

        Args: 
            cfg (Config): experiment configuration.
            symmetry (Symmetry): reflection symmetry of the environment.
            seed (int): seed for the action sampler.

        Returns: 
            None
        """
        super().__init__(cfg, symmetry, seed) 
        self.rng = np.random.default_rng(seed) 
        self.net = self.build_net("action")

    def choose_action(self, obs, deterministic = False):
        """
        Samples a uniformly random action for every environment.

        Args: 
            obs (np.ndarray): observations, shape [N, obs_dim]; only N is used.
            deterministic (bool): ignored here.

        Returns: 
            np.ndarray: random integer actions, shape [N].
        """
        return self.rng.integers(self.sym.n_actions, size = len(obs))

    def observe(self, tr): 
        """
        Ignores the transition. 

        Args: 
            tr (dict): Transition (unused).

        Returns: 
            None
        """
        pass

    def update(self): 
        """
        Does nothing.

        Args: 
            None

        Returns: 
            dict: always {}
        """
        return {}

    def networks(self): 
        """
        Exposes the untrained network so the diagnostics pipeline can be executed.

        Args: 
            None

        Returns: 
            dict: {"q": the untrained network}
        """
        return {"q": self.net}