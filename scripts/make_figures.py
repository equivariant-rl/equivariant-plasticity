"""
Regenerates every PQN analysis, figure, and table from the run logs, in order,
then copies the paper's figures into paper/figures/.

Steps (each is the same command you would type by hand, run as its own process):
    1. analyze_main          probe and gap outcomes      -> summary.csv
    2. analyze_recovery      recovery after flips         -> recovery_summary.csv
    3. analyze_diagnostics   diagnostics at task 19       -> diagnostics_summary.csv
    4. check_equivariance    trained-network equivariance -> equivariance.csv (prints PASS/FAIL)
    5. analyze_blocks        ablation contrasts           -> blocks_summary.csv
    6. plot_main, plot_headline, plot_diagnostics, plot_blocks, plot_width, plot_recovery,
       plot_algorithms (probe, return, weight norm), plot_ablations,
       plot_recovery_algorithms                                    -> fig_*.pdf/.png
    7. make_table            LaTeX + PNG tables           -> paper/tables/

The trainability probe is the slow step (hours for all 105 runs), so it is skipped
by default and the probe.csv already in each run folder is used; pass --probe to
redo it first.

Run from the repo root:
    python -m scripts.make_figures             # PQN: analyses, figures, tables
    python -m scripts.make_figures --probe     # also re-probe every run first
    python -m scripts.make_figures --algo sac  # discrete SAC: results/sac_main -> *_sac files

Stops at the first step that fails.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from scripts.make_table import ALGO_NAMES, suffix
from src.analysis.load import find_runs


def run(module: str, *args: str) -> None:
    """
    Runs one script as `python -m module args` and stops everything if it fails.

    Args:
        module (str): the script's module path, e.g. "scripts.analyze_main".
        *args (str): its command-line arguments.

    Returns:
        None
    """
    print(f"\n=== {module} {' '.join(args)}", flush=True)
    start = time.time()
    subprocess.run([sys.executable, "-m", module, *args], check=True)
    print(f"=== done in {time.time() - start:.0f}s", flush=True)


def probe_all(roots: list[str], jobs: int) -> None:
    """
    Re-runs the trainability probe on every finished run under the roots, several
    runs at a time (each probe process uses one thread).

    Args:
        roots (list[str]): results folders to search.
        jobs (int): number of runs probed at once.

    Returns:
        None
    """
    runs = [r for root in roots for r in find_runs(root)[0]]
    print(f"\n=== probing {len(runs)} runs, {jobs} at a time", flush=True)

    def probe(run_dir: str) -> int:
        return subprocess.run([sys.executable, "-m", "scripts.trainability_probe", run_dir]).returncode

    # Exit codes, not file checks: every run already has an old probe.csv
    with ThreadPoolExecutor(jobs) as pool:
        codes = list(pool.map(probe, runs))
    failed = [r for r, code in zip(runs, codes) if code != 0]
    if failed:
        sys.exit(f"probe failed for {len(failed)} runs, e.g. {failed[0]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default="pqn", choices=list(ALGO_NAMES))
    p.add_argument("--main-root", default=None, help="default results/<algo>_main")
    p.add_argument("--blocks-root", default=None, help="default results/<algo>_blocks")
    p.add_argument("--paper", default="paper")
    p.add_argument("--probe", action="store_true", help="re-probe every run first (slow)")
    p.add_argument("--jobs", type=int, default=5, help="runs probed at once with --probe")
    a = p.parse_args()
    main_root = a.main_root or f"results/{a.algo}_main"
    blocks_root = a.blocks_root or f"results/{a.algo}_blocks"
    has_blocks = os.path.isdir(blocks_root) and len(find_runs(blocks_root)[0]) > 0
    has_width = (a.algo == "pqn" and has_blocks
                 and os.path.isdir(os.path.join(blocks_root, "width_32")))

    analysis_algo = "sac_discrete" if a.algo == "sac" else a.algo
    main_args = ["--root", main_root, "--algo", analysis_algo]
    both_args = ["--main-root", main_root, "--blocks-root", blocks_root,
                 "--algo", analysis_algo]
    start = time.time()

    if a.probe:
        probe_all([main_root] + ([blocks_root] if has_blocks else []), a.jobs)

    # Analyses (each writes CSVs next to the runs)
    run("scripts.analyze_main", *main_args)
    run("scripts.analyze_recovery", *main_args)
    run("scripts.analyze_diagnostics", *main_args)
    run("scripts.check_equivariance", *main_args)
    if has_blocks:
        run("scripts.analyze_blocks", *both_args)
    else:
        print(f"\n=== no finished runs in {blocks_root}; block analysis and figure skipped")

    # Figures and tables (read the CSVs above)
    run("scripts.plot_main", *main_args)
    run("scripts.plot_headline", *main_args)
    run("scripts.plot_diagnostics", *main_args)
    if has_blocks:
        run("scripts.plot_blocks", *both_args)
    if has_width:
        run("scripts.plot_width", "--blocks-root", blocks_root)
    run("scripts.plot_recovery", *main_args)
    run("scripts.plot_algorithms", f"--{a.algo}-root", main_root)
    for metric in ["return", "weight_norm"]:
        run("scripts.plot_algorithms", f"--{a.algo}-root", main_root, "--metric", metric)
    if has_blocks:
        run("scripts.plot_ablations", f"--{a.algo}-blocks", blocks_root)
    run("scripts.plot_recovery_algorithms", f"--{a.algo}-root", main_root)
    run("scripts.make_table", "--algo", a.algo, "--root", main_root, "--blocks-root", blocks_root,
        "--out", os.path.join(a.paper, "tables"))

    # Copy the paper's figures (PDF for LaTeX, PNG for slides and the poster). Each
    # algorithm's figures get its suffix (none for PQN), so runs never overwrite each
    # other; the cross-algorithm figure is shared.
    out = os.path.join(a.paper, "figures")
    os.makedirs(out, exist_ok=True)
    figures = [(main_root, "fig_headline"), (main_root, "fig_probe"),
               (main_root, "fig_diagnostics"), (main_root, "fig_recovery")]
    if has_blocks:
        figures.append((blocks_root, "fig_blocks"))
    if has_width:
        figures.append((blocks_root, "fig_width"))
    copies = [(root, name, name + suffix(a.algo)) for root, name in figures]
    copies.append(("results", "fig_algorithms", "fig_algorithms"))

    for root, name, dest in copies:
        for ext in ["pdf", "png"]:
            shutil.copy2(os.path.join(root, f"{name}.{ext}"), os.path.join(out, f"{dest}.{ext}"))
    print(f"\n=== figures copied to {out}/: {', '.join(d for _, _, d in copies)}")
    print(f"=== all done in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()