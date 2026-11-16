"""
Experiment configurations.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import yaml

@dataclass
class Config:
    """
    Every setting that's needed to reproduce one run.
    Written to the results folder so we know how runs were produced.
    """
    name: str = ""                                      # run folder name; auto-generated if empty
    env_id: str = "CartPole-v1"
    algo: str = "random"                                # key in src.algorithms.ALGORITHMS
    network: str = "standard"                           # standard | equivariant
    augment: bool = False                               # reflection data augmentation
    hidden: int = 64                                    # hidden width of every MLP
    n_layers: int = 2                                   # number of hidden layers
    layer_norm: bool = False
    activation: str = "relu"
    n_tasks: int = 20
    steps_per_task: int = 50_000                        # GLOBAL env steps (summed over parallel envs)
    task_seed: int = 0                                  # task sequence is the same for every seed/algorithm
    change_reward: bool = True                          # to vary the symmetric reward shaping between tasks
    num_envs: int = 1
    seed: int = 0
    fresh_per_task: bool = False                        # re-initialize the agent at every task (upper-bound reference)
    diag_every: int = 5_000                             # global steps between diagnostic snapshots
    diag_states: int = 256                              # size of the fixed reference batch for diagnostics
    log_every: int = 1_000                              # global steps between training-metric log lines
    out_dir: str = "results"
    algo_kwargs: dict = field(default_factory=dict)     # algorithm-specific hyperparameters (i.e. lr, gamma, ...)

    @property
    def run_name(self) -> str: 
        """
        Builds the folder name for this run. 

        Default includes env, algorithm, network kind, augmentation, fresh reference, and seed.

        Args: 
            None
        
        Returns: 
            str: folder name used under out_dir.
        """
        # If a custom name for the run was explicitly specified, use it, rather than the
        # name we build below
        if self.name: 
            return self.name

        # Build base ta combining environment, algorithm choice, and network architecture
        tags = f"{self.env_id}_{self.algo}_{self.network}"
        # Append flags for reflection augmentation or fresh initialization per task, if enabled
        tags += "_aug" if self.augment else ""
        tags += "_fresh" if self.fresh_per_task else ""
        # Append seed to form the final unique run folder name
        return f"{tags}_s{self.seed}"

    def validate(self): 
        """
        Validate parameters passed into the experiment.

        Args: 
            None

        Returns: 
            None

        Raises: 
            ValueError: if any experiment setting is inconsistent.
        """
        # Ensures the selected network architecture is supported
        if self.network not in ("standard", "equivariant"):
            raise ValueError(f"unknown network '{self.network}'")

        # Each loop itertation advances the clock by num_envs, so boundaries must be multiples of it
        if self.steps_per_task % self.num_envs or self.diag_every % self.num_envs: 
            raise ValueError("steps_per_task and diag_every must be divisible by num_envs")
    
        # Guarantees a diagnostic snapshot lands exactly at the end of every task
        if self.steps_per_task % self.diag_every:
            raise ValueError("steps_per_task must be divisible by diag_every "
                             "(so a diagnostic lands exactly at each task boundary)")

def load_config(path: str, overrides: dict | None = None) -> Config:
    """
    Reads a YAML file into a Config. applies command-line overrides on top, 
    has validation for misspelled keys and validation for the result.

    Args: 
        path (str): path to the YAML config file.
        overrides (dict | None): fields that replace values from the file.

    Returns: 
        Config: a validated configuration object.
    """
    # Open and parse the YAML configuration file into a dictionary (defaulting to empty if blank)
    with open(path) as f: 
        raw = yaml.safe_load(f) or {}
    # Merge any runtime overrides into the raw configuration dictionary
    raw.update(overrides or {})

    # Identify an unexpected or misspelled keys not defined in the Config dataclass fields
    unknown = set(raw) - set(Config.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")

    # Instantiate the Config dataclass using the validated dictionary parameters
    cfg = Config(**raw)
    # Run parameter consistency and divisibility checks
    cfg.validate()

    # Return the fully validated configuration object
    return cfg