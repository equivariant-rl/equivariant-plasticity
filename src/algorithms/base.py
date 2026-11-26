"""
Baseline for the algorithms. Each algorithm should implement: 

    choose_action(obs, deterministic = False)        
                    obs [N, obs_dim] float32 -> int actions [N]
    observe(tr)     tr = dict(obs, action, reward, terminated, truncated, next_obs) 
    update()        called after every env step, return dict of scalar metrics
                    ({} when no gradient step happened)
    networks()      {name: nn.Module} for diagnostics, each supports net(x, return_acts = True)

And should override: 

    optimizers()    list of every torch optimizer the algorithm uses, so ReDo can reset
                    optimizer state. Must be non-empty for any algorithm that trains

Networks are built with self.build_net("action" | "value").
Hyperparameters live in cfg.algo_kwargs.
If cfg.augment is True, use self.reflect(tr) to get the mirrored transition.
Bootstrap with (1 - terminated), not (1 - truncated).
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from src.config import Config
from src.envs.symmetry import Symmetry
from src.networks import make_network

class Algorithm(ABC):
    """
    Base class every algorithm (PPO, PQN, discrete SAC) inherits from. It holds
    the config and symmetry and provides helpers for building networks and mirroring
    data.
    """
    def __init__(self, cfg: Config, symmetry: Symmetry, seed: int):
        """
        Stores the shared context. Subclasses call super().__init__ first, then build 
        their own networks, optimizers, and buffers.

        Args: 
            cfg (Config): experiment configuration (algorithm hyperparameters are 
                in cfg.algo_kwargs).
            symmetry (Symmetry): reflection symmetry of the environment.
            seed (int): seed for any randomness inside the algorithm.

        Returns: 
            None
        """
        # Store shared configuration, symmetry group, and RNG seed
        self.cfg, self.sym, self.seed = cfg, symmetry, seed

        # Cache number of parallel environments for buffer/batch sizing
        self.num_envs = cfg.num_envs  

    def build_net(self, output: str = "action", role: str | None= None):
        """
        Builds a network of the kind the config asks for (standard or equivariant) 
        with the configured width, depth, activation, and LayerNorm.

        Args: 
            output (str): "action" for logits/Q-values [B, n_actions], 
                "value" for V(s) [B, 1].
            role (str | None): "actor" or "critic", selecting the network_actor or 
                network_critic override. Defaults to "actor" for output="action" and 
                "critic" for output="value". Q-networks (PQN, SAC critics) should pass 
                role="critic".

        Returns: 
            nn.Module: the new network; supports net(x, return_acts = True).
        """
        # Local alias to keep the factory call readable
        c = self.cfg

        # Default role is derived from the output type
        if role is None: 
            role = "actor" if output == "action" else "critic"

        # Per-role override for the equivariance-location ablation; 
        # falls back to c.network
        kind = c.network 
        if role == "actor" and c.network_actor:
            kind = c.network_actor
        elif role == "critic" and c.network_critic:
            kind = c.network_critic

        # Instantiate the configured architecture (e.g., MLP or equivariant net)
        # using global hyperparameters
        return make_network(kind, self.sym, output, hidden = c.hidden, n_layers = c.n_layers, 
                            activation = c.activation, layer_norm = c.layer_norm) 

    def reflect(self, tr: dict) -> dict: 
        """
        Returns the mirror image of a transition for data augmentation. Observations
        are reflected and the action is permuted. Rewards and done flags are unchanged
        because every task is mirror-symmetric.

        Args: 
            tr (dict): transition with obs, action, reward, terminated, truncated, 
                next_obs.
            
        Returns: 
            dict: a new transition dict with mirrored obs, next_obs, and action.
        """
        # Shallow copy so the original transition dict isn't mutated in-place
        out = dict(tr) 

        # Apply state reflection to the current observation 
        out["obs"] = self.sym.reflect_obs(tr["obs"])

        # Apply reflection to the next observation
        out["next_obs"] = self.sym.reflect_obs(tr["next_obs"])

        # Permute discrete action indices to match the mirror state
        out["action"] = self.sym.reflect_action(tr["action"])

        # Rewards and terminal flags carry over unchanged due to task symmetry
        return out

    @abstractmethod
    def choose_action(self, obs, deterministic: bool = False):
        """
        Chooses an action for every method. 
        
        Args: 
            obs (np.ndarray): observations, shape [N, obs_dim], float32.
            deterministic (bool): if true, pick the greedy action instead of sampling.

        Returns: 
            np.ndarray: Integer actions, shape [N].
        """
        ...

    @abstractmethod
    def observe(self, tr: dict) -> None: 
        """
        Receives the transition produced by the last env step so the algorithm can store
        it (rollout buffer or replay buffer). 

        Boostrap with (1 - terminated).

        Args: 
            tr (dict): obs, action, reward, terminated, truncated, next_obs; 
                next_obs is the true next observation, even when the episode just ended.

        Returns: 
            None
        """
        ...

    @abstractmethod
    def update(self) -> dict:
        """
        Called after every env step. 

        Does a gradient update only when the algorithm is ready to (i.e. full rollout for PPO, 
            replay schedule for PQN/SAC).

        Args: 
            None

        Returns: 
            dict: Scalar training metrics (losses, entropy, ...) or {} if nothing happened.
        """
        ...

    @abstractmethod
    def networks(self) -> dict: 
        """
        Gets the networks whose plasticity should be measured.

        Args: 
            None

        Returns 
            dict: Mapping from a name (e.g. "actor", "q") to an nn.Module that supports 
                net(x, return_acts = True).
        """
        ...

    def optimizers(self) -> list: 
        """
        Returns every torch optimizer the algorithm uses, so interventions such as ReDo
        can reset optimizer state for reinitialized weights. 

        Algorithms override this.

        Args: 
            None

        Returns: 
            list: torch optimizers (empty by default).
        """
        return []

    def reinit_learner(self, seed: int) -> None: 
        """
        Re-initializes the learnable parts of the agent (network weights and optimizer state) 
        while keeping everything else, such as exploration schedules and step counters. 
        Used by the reinitialized-agent reference with reinit_per_task="network", so that 
        reference differs from the continual agent only in its network. 

        Algorithms with networks override this. 

        Args: 
            seed (int): seed for the new network weights. 

        Returns: 
            None
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement reinit_learner")