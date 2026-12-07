"""
Exploratory block contrasts.

Each arm pairs a set of continual runs with a reinitialized reference 
and gives the primary probe outcome per continual seed (analyze_main.probe_outcome, 
tasks 10-19).

The width sweep (width_32, width_128, width_256 under the blocks root) adds one
arm per width and network kind, and an equivariant - standard contrast per width.

Contrasts are IQM differences between arms with 95% bootstrap CIs. 
The blocks are exploratory: no multiplicity correction. 

Arms that share a reference (redo and standard both use the main grid's 
standard reinit runs) are bootstrapped independently, which counts the 
reference's uncertainty twice and makes those CIs slightly conservative.

Run from the repo root, after scripts.trainability_probe on both roots: 
    python -m scripts.analyze_blocks

Writes results/pqn_blocks/blocks_summary.csv
"""

import argparse
import os
import numpy as np
import pandas as pd

import scripts.analyze_main as am

# arm name -> ((block, condition, reinit) of the continual runs, (block, condition, reinit) 
# of the reference)

ARMS = {
    "standard": (("main", "standard", "none"), ("main", "standard", "network")),
    "equivariant": (("main", "equivariant", "none"), ("main", "equivariant", "network")),
    "redo": (("redo", "standard", "none"), ("main", "standard", "network")),
    "equiv_redo": (("equiv_redo", "equivariant", "none"), ("main", "equivariant", "network")),
    "ln_off_standard": (("ln_off", "standard", "none"), ("ln_off", "standard", "network")),
    "ln_off_equivariant": (("ln_off", "equivariant", "none"), ("ln_off", "equivariant", "network")),
    "matched_compute": (("matched_compute", "standard", "none"), ("matched_compute", "standard", "network")),
    "standard_agent_ref": (("main", "standard", "none"), ("reinit_agent", "standard", "agent")),
    "width32_standard": (("width_32", "standard", "none"), ("width_32", "standard", "network")),
    "width32_equivariant": (("width_32", "equivariant", "none"), ("width_32", "equivariant", "network")),
    "width128_standard": (("width_128", "standard", "none"), ("width_128", "standard", "network")),
    "width128_equivariant": (("width_128", "equivariant", "none"), ("width_128", "equivariant", "network")),
    "width256_standard": (("width_256", "standard", "none"), ("width_256", "standard", "network")),
    "width256_equivariant": (("width_256", "equivariant", "none"), ("width_256", "equivariant", "network")),
}

# The contrasts: (name, arm x, arm y), each reported as x - y
CONTRASTS = [
    ("redo - standard", "redo", "standard"),
    ("equiv_redo - equivariant", "equiv_redo", "equivariant"),
    ("ln_off: equivariant - standard", "ln_off_equivariant", "ln_off_standard"),
    ("equivariant - matched_compute", "equivariant", "matched_compute"), 
    ("agent ref - network ref (standard)", "standard_agent_ref", "standard"),
    ("width 32: equivariant - standard", "width32_equivariant", "width32_standard"),
    ("width 128: equivariant - standard", "width128_equivariant", "width128_standard"),
    ("width 256: equivariant - standard", "width256_equivariant", "width256_standard"),
]

def load_all(main_root: str, blocks_root: str, algo: str = 'pqn') -> pd.DataFrame:
    """
    Per-(run, task) probe table for the main grid and every block, with a block
    column ("main", or the folder name under blocks_root).

    Args: 
        main_root (str): the main grid's results folder.
        blocks_root (str): the blocks' results folder (results/pqn_blocks/<block>/<kind>/<run>).

    Returns: 
        pd.DataFrame: analyze_main.load_tables from both roots, plus "block".
    """
    main = am.load_tables(main_root, algo=algo).assign(block="main")
    blocks = am.load_tables(blocks_root, algo=algo) 

    # The block is the first folder under blocks_root, so a hidden-91 "standard" run
    # can never be mixed up with a main-grid "standard" run
    blocks["block"] = [os.path.relpath(d, blocks_root).split(os.sep)[0] for d in blocks.run_dir]
    return pd.concat([main, blocks], ignore_index=True)

def arm_matrices(df: pd.DataFrame, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Continual and reference probe-loss matrices (seeds x tasks 10-19) for one arm. 

    Args: 
        df (pd.DataFrame): table from load_all.
        arm (str): a key of ARMS.

    Returns: 
        tuple: (C, R) as numpy arrays.
    """
    (cb, cc, cr), (rb, rc, rr) = ARMS[arm]
    _, C = am.task_matrix(df[df.block == cb], "probe_loss", cc, cr)
    _, R = am.task_matrix(df[df.block == rb], "probe_loss", rc, rr)
    return C, R

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--main-root", default="results/pqn_main")
    p.add_argument("--blocks-root", default="results/pqn_blocks")
    p.add_argument("--algo", default="pqn", choices=["pqn", "sac_discrete", "ppo"])
    a = p.parse_args()

    df = load_all(a.main_root, a.blocks_root, algo=a.algo)
    rng = np.random.default_rng(am.BOOT_SEED)

    # Each arm: IQM of the probe outcome over continual seeds, 
    # with a 95% bootstrap CI
    rows, boots, iqms = [], {}, {}
    arms = [k for k in ARMS if not k.startswith("width")] if a.algo == "sac_discrete" else list(ARMS)
    contrasts = [c for c in CONTRASTS if not c[0].startswith("width")] if a.algo == "sac_discrete" else CONTRASTS
    for arm in arms: 
        C, R = arm_matrices(df, arm) 
        vals = am.probe_outcome(C, R) 
        iqms[arm] = am.iqm(vals) 
        boots[arm] = am.bootstrap_iqm(C, R, am.probe_outcome, rng) 
        lo, hi = np.percentile(boots[arm], [2.5, 97.5]) 
        rows.append({"estimate": arm, "n_continual": len(C), "n_reinit": len(R), 
                     "iqm": iqms[arm], "ci_low": lo, "ci_high": hi, "p": np.nan})

    # Contrast between arms (x - y; negative means x loses less plasticity)
    for name, x, y in contrasts: 
        d = boots[x] - boots[y]
        lo, hi = np.percentile(d, [2.5, 97.5]) 
        rows.append({"estimate": name, "iqm": iqms[x] - iqms[y], "ci_low": lo, "ci_high": hi, 
                     "p": am.bootstrap_p(d)})

    summary = pd.DataFrame(rows) 
    summary.to_csv(os.path.join(a.blocks_root, "blocks_summary.csv"), index=False)

    pd.set_option("display.width", 160) 
    print("probe outcome (IQM over seeds, 95% bootstrap CI); exploratory, no multiplicity correction:")
    print(summary.round(4).to_string(index=False)) 

if __name__ == "__main__":
    main()