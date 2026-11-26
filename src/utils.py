"""
Shared helpers.
"""
import random 
import numpy as np
import torch
import os
import platform
import subprocess
from datetime import datetime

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

def provenance() -> dict: 
    """
    Records which code, packages, and machine produced a run: git commit, whether the
    working tree had uncommitted changes, package versions, host, and Slurm job ids.

    Args: 
        None

    Returns: 
        dict: provenance fields; git fields are None if git is unavailable.
    """
    import gymnasium, numpy, torch

    # Run git from the repo root, wherever the script was launched from 
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def git(*args):
        try: 
            return subprocess.run(["git", *args], cwd=repo, capture_output=True,
                                  text=True, check=True).stdout.strip()

        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain")

    return dict(
        git_commit=git("rev-parse", "HEAD"),
        git_dirty=None if status is None else bool(status),          # True = uncommitted changes when the run started
        python=platform.python_version(),
        torch=str(torch.__version__),
        gymnasium=str(gymnasium.__version__),
        numpy=str(numpy.__version__),
        hostname=platform.node(),
        slurm_job_id=os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"),
        slurm_array_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"),
        started=datetime.now().isoformat(timespec="seconds"),
    )