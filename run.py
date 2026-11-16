"""
python run.py --config experiments/configs/smoke_random.yaml [--seed 3] [--set network = equivariant hidden=128]
"""
import argparse
import yaml
from src.config import load_config
from src.runner import run

def main():
    """
    Command-line entry point: parses arguments, builds the config (file plus overrides),
    runs the experiment, and prints where the logs went.

    Args: 
        None (reads --config, --seed, and --set from the command line).

    Returns: 
        None
    """
    p = argparse.ArgumentParser()
    p.add_argument("--config", required = True)
    p.add_argument("--seed", type = int) 
    p.add_argument("--set", nargs = "*", default = [], help = "key = value overrides for any config field")
    a = p.parse_args()

    overrides = {k: yaml.safe_load(v) for k, v in (kv.split("=", 1) for kv in a.set)}

    if a.seed is not None:
        overrides["seed"] = a.seed

    print("results in: ", run(load_config(a.config, overrides)))

if __name__ == "__main__":
    main()