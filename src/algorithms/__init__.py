from .base import Algorithm 
from .random_policy import RandomAlgorithm
from .pqn import PQN
from .sac_discrete import SACDiscrete
from .ppo import PPO

ALGORITHMS = {
    "random": RandomAlgorithm,
    "pqn": PQN,
    "sac_discrete": SACDiscrete,
    "ppo": PPO,
}

def make_algorithm(cfg, symmetry, seed): 
    """
    Instantiates the algorithm named in the config.

    Args: 
        cfg (Config): experiment configuration; cfg.algo selects the class.
        symmetry (Symmetry): reflection symmetry of the environment.
        seed (int): seed passed to the algorithm.

    Returns: 
        Algorithm: a new algorithm instance.

    Raises: 
        KeyError: if cfg.algo is not registered in ALGORITHMS.
    """
    return ALGORITHMS[cfg.algo](cfg, symmetry, seed)