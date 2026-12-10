"""
LaTeX tables for the paper, generated from the analysis CSVs and the runs' saved
configs.

    table_main.tex             probe (primary), plasticity gap, recovery after flips,
                               and fresh-network learning speed: per condition and
                               both contrasts (equivariant - standard, equivariant - augment)
    table_diagnostics.tex      srank, dormant fraction, weight norm at task 19, continual
                               and fresh networks, with contrasts on continual runs
    table_hyperparameters.tex  the main grid's settings, read from every run's config.yaml
                               and the agent it builds (Appendix A)
    table_blocks.tex           every block arm and the block contrasts, with the width
                               contrasts when the sweep exists

Every cell is IQM over seeds [95% stratified bootstrap CI]. Recovery and learning
speed are shown as typical steps (exp of the mean log steps) and their contrasts as
ratios; p-values are bootstrap p-values, Holm-corrected for the primary outcome only.
The hyperparameter table has no statistics: it is the settings every run shared.

Run from the repo root, after analyze_main, analyze_recovery, analyze_diagnostics,
and analyze_blocks:
    python -m scripts.make_table              # PQN: results/pqn_main -> table_main.tex, ...
    python -m scripts.make_table --algo sac   # results/sac_main -> table_main_sac.tex, ...

Writes paper/tables/table_main.tex, table_diagnostics.tex (full width),
table_hyperparameters.tex and table_blocks.tex (one column), plus a .png of each.
Needs \\usepackage{booktabs} in the paper; the PNGs need pdflatex and pdftoppm
on the PATH (skipped with a warning if either is missing).
"""

import argparse
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import yaml

from src.algorithms import make_algorithm
from src.analysis.load import find_runs
from src.config import load_config
from src.envs.symmetry import SYMMETRIES

CONDS = ["standard", "augment", "equivariant"]
CONTRASTS = ["delta_arch", "delta_aug"]
HEADER = ["Standard", "Augment", "Equivariant", "Equiv.\\,$-$\\,Std.", "Equiv.\\,$-$\\,Aug."]
# Algorithm name as it appears in captions
ALGO_NAMES = {"pqn": "PQN", "sac": "Discrete SAC", "ppo": "PPO"}


def num(x: float, d: int = 2) -> str:
    """A number in math mode, so negatives get a real minus sign."""
    return f"${x:.{d}f}$"


def stack(top: str, bottom: str) -> str:
    """Two lines in one cell: the estimate on top, its CI below in smaller type."""
    return f"\\begin{{tabular}}[t]{{@{{}}c@{{}}}}{top} \\\\ {{\\footnotesize {bottom}}}\\end{{tabular}}"


def interval(est: float, lo: float, hi: float, d: int = 2, extra: str = "") -> str:
    """Estimate (plus optional p-value) on top, its 95% CI below."""
    top = num(est, d) + (f" ({extra})" if extra else "")
    return stack(top, f"[{num(lo, d)}, {num(hi, d)}]")


def pval(p: float) -> str:
    """Bootstrap p-value; 10,000 resamples cannot resolve below 0.001."""
    if p < 0.001:
        return "$p<0.001$"
    return f"$p={p:.3f}$" if p < 0.01 else f"$p={p:.2f}$"   # 3 decimals so 0.004 is not shown as 0.00


def steps(r: pd.Series) -> str:
    """Typical steps in thousands, from IQM and CI of mean log steps."""
    return stack(f"{np.exp(r.iqm) / 1e3:.1f}k", f"[{np.exp(r.ci_low) / 1e3:.1f}, {np.exp(r.ci_high) / 1e3:.1f}]")


def ratio(r: pd.Series) -> str:
    """A log-scale contrast as a ratio of typical steps, with its CI and p-value."""
    return stack(f"$\\times${np.exp(r.iqm):.2f} ({pval(r.p)})", f"[{np.exp(r.ci_low):.2f}, {np.exp(r.ci_high):.2f}]")

def or_na(f) -> str:
    """
    Calls f() and returns its text, or "n/a" when a row it needs is missing
    (e.g. PPO has no augment runs yet, so summary.csv has no augment rows).

    Args:
        f: a no-argument function that formats one table cell.

    Returns:
        str
    """
    try:
        return f()
    except KeyError:
        return "n/a"

def table(rows: list[list[str]], header: list[str], first: str, caption: str, label: str,
          wide: bool = True) -> str:
    """
    A booktabs table with a left-aligned first column and two-line cells.

    Args:
        rows (list): one list of cell strings per row; a row of [None] adds a midrule.
        header (list): column headers after the first.
        first (str): header of the first column.
        caption (str): table caption.
        label (str): LaTeX label.
        wide (bool): table* across both columns (True) or table in one column (False).

    Returns:
        str: the LaTeX source.
    """
    env = "table*" if wide else "table"
    lines = [f"\\begin{{{env}}}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\begin{tabular}{l" + "c" * len(header) + "}", "\\toprule",
             " & ".join([first] + header) + " \\\\", "\\midrule"]
    for row in rows:
        # Each row holds two-line cells, so add a little space after it
        lines.append("\\midrule" if row == [None] else " & ".join(row) + " \\\\ \\addlinespace")
    lines += ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}"]
    return "\n".join(lines) + "\n"

def suffix(algo: str) -> str:
    """
    File-name and label suffix for an algorithm: none for PQN, so its tables keep
    the names main.tex already uses; "_sac" or "_ppo" otherwise.

    Args:
        algo (str): a key of ALGO_NAMES.

    Returns:
        str
    """
    return "" if algo == "pqn" else f"_{algo}"

def main_table(root: str, algo: str = "pqn") -> str:
    """Primary and secondary outcomes of the main grid."""
    s = pd.read_csv(os.path.join(root, "summary.csv")).set_index(["outcome", "estimate"])
    r = pd.read_csv(os.path.join(root, "recovery_summary.csv")).set_index(["outcome", "estimate"])

    rows = []
    # Probe (primary): Holm-corrected p for the contrasts
    rows.append(["Probe plasticity loss$^\\dagger$"]
                + [or_na(lambda: interval(*s.loc[("probe", c), ["iqm", "ci_low", "ci_high"]])) for c in CONDS]
                + [or_na(lambda: interval(*s.loc[("probe", c), ["iqm", "ci_low", "ci_high"]],
                                          extra=pval(s.loc[("probe", c), "p_holm"]))) for c in CONTRASTS])
    # Plasticity gap (secondary): uncorrected p
    rows.append(["Plasticity gap (return)"]
                + [or_na(lambda: interval(*s.loc[("gap", c), ["iqm", "ci_low", "ci_high"]], d=3)) for c in CONDS]
                + [or_na(lambda: interval(*s.loc[("gap", c), ["iqm", "ci_low", "ci_high"]], d=3,
                                          extra=pval(s.loc[("gap", c), "p"]))) for c in CONTRASTS])
    # Recovery and learning speed: typical steps, contrasts as ratios
    for name, label in [("recovery_after_flips", "Recovery after flips (steps)"),
                        ("fresh_learning_speed", "Fresh-network learning (steps)")]:
        rows.append([label] + [or_na(lambda: steps(r.loc[(name, c)])) for c in CONDS]
                    + [or_na(lambda: ratio(r.loc[(name, c)])) for c in CONTRASTS])

    caption = (f"Main {ALGO_NAMES[algo]} results on CartPole (10 seeds per condition, tasks 10--19). IQM over seeds "
               "[95\\% stratified bootstrap CI]. Probe: log probe loss of the continual network minus "
               "that of fresh networks (0 = no plasticity loss; lower is better). Steps: typical steps "
               "to reach a return of 475 (lower is better); contrasts are ratios. ")
    if all(("probe", c) in s.index for c in CONTRASTS):
        caption += "$^\\dagger$Primary outcome; $p$ Holm-corrected over its two contrasts."
    else:
        # A condition has no finished runs: its columns are n/a and the primary p-value is not
        # corrected for the contrast that could not be computed.
        caption += "$^\\dagger$Primary outcome. n/a: no finished runs. The $p$ shown is uncorrected."
    return table(rows, HEADER, "Outcome", caption, "tab:main" + suffix(algo))


def diagnostics_table(root: str, algo: str = "pqn") -> str:
    """Diagnostics at the end of task 19, continual and fresh networks."""
    d = pd.read_csv(os.path.join(root, "diagnostics_summary.csv")).set_index(["diagnostic", "runs", "estimate"])

    rows = []
    for k, label in [("srank", "srank"), ("dormant/mean", "Dormant fraction"), ("weight_norm", "Weight norm")]:
        dec = 1 if k != "dormant/mean" else 3
        rows.append([f"{label}, continual"]
                    + [or_na(lambda: interval(*d.loc[(k, "none", c), ["iqm", "ci_low", "ci_high"]], d=dec)) for c in CONDS]
                    + [or_na(lambda: interval(*d.loc[(k, "none", c), ["iqm", "ci_low", "ci_high"]], d=dec,
                                              extra=pval(d.loc[(k, "none", c), "p"]))) for c in CONTRASTS])
        rows.append([f"{label}, fresh"]
                    + [or_na(lambda: interval(*d.loc[(k, "network", c), ["iqm", "ci_low", "ci_high"]], d=dec)) for c in CONDS]
                    + ["", ""])

    caption = (f"{ALGO_NAMES[algo]} diagnostics at the end of task 19 (exploratory; no multiplicity correction). IQM over 10 "
               "seeds [95\\% bootstrap CI]. srank and dormant fraction swing strongly from task to task "
               "(Appendix figure), so their task-19 contrasts are fragile.")
    return table(rows, HEADER, "Diagnostic", caption, "tab:diagnostics" + suffix(algo))


def blocks_table(blocks_root: str, algo: str = "pqn") -> str:
    """Every block arm and the block contrasts, with the width contrasts when the sweep exists."""
    b = pd.read_csv(os.path.join(blocks_root, "blocks_summary.csv")).set_index("estimate")

    arms = [("standard", "Standard"), ("equivariant", "Equivariant"),
            ("redo", "Standard + ReDo"), ("equiv_redo", "Equivariant + ReDo"),
            ("matched_compute", "Standard, matched compute"),
            ("standard_agent_ref", "Standard, agent reference"),
            ("ln_off_standard", "Standard, no LayerNorm"), ("ln_off_equivariant", "Equivariant, no LayerNorm")]
    contrasts = [("redo - standard", "ReDo $-$ standard"),
                 ("equiv_redo - equivariant", "Equiv.\\ + ReDo $-$ equiv."),
                 ("equivariant - matched_compute", "Equiv.\\ $-$ matched compute"),
                 ("agent ref - network ref (standard)", "Agent $-$ network reference"),
                 ("ln_off: equivariant - standard", "No LayerNorm: equiv.\\ $-$ std.")]

    # Width sweep contrasts: only when the sweep was run (PQN), so other algorithms' blocks still work
    widths = [(f"width {h}: equivariant - standard", f"Width {h}: equiv.\\ $-$ std.") for h in (32, 128, 256)]
    contrasts += [c for c in widths if c[0] in b.index]

    rows = [[label, f"{int(b.loc[a, 'n_continual'])}", interval(*b.loc[a, ["iqm", "ci_low", "ci_high"]])]
            for a, label in arms]
    rows.append([None])
    rows += [[label, "", interval(*b.loc[c, ["iqm", "ci_low", "ci_high"]], extra=pval(b.loc[c, "p"]))]
             for c, label in contrasts]

    caption = (f"Extra {ALGO_NAMES[algo]} blocks (exploratory; 5 seeds per block, no multiplicity correction). Probe "
               "plasticity loss over tasks 10--19, IQM [95\\% bootstrap CI]. LayerNorm-off arms are "
               "measured against LayerNorm-off fresh networks. Matched compute: standard network with hidden size 91. "
               "Width $h$: hidden size $h$, each network measured against fresh networks of the same width and kind.")
    return table(rows, ["Seeds", "Probe plasticity loss"], "Arm or contrast", caption, "tab:blocks" + suffix(algo), wide=False)

def pqn_rows(agent, cfg) -> list[list[str]]:
    """PQN's own hyperparameters, read from the agent so defaults are included."""
    return [["Optimizer", type(agent.opt).__name__],
            ["Learning rate (constant)", f"{agent.lr:g}"],
            ["Discount $\\gamma$", f"{agent.gamma:g}"],
            ["$\\lambda$ of the $\\lambda$-returns", f"{agent.lam:g}"],
            ["Parallel environments", f"{cfg.num_envs}"],
            ["Rollout length per environment", f"{agent.rollout_len}"],
            ["Epochs per rollout", f"{agent.epochs}"],
            ["Minibatches per epoch",
             f"{agent.minibatches} $\\times$ {cfg.num_envs * agent.rollout_len // agent.minibatches} transitions"],
            ["$\\epsilon$-greedy", f"${agent.eps_start:g} \\to {agent.eps_end:g}$ in {agent.eps_decay_steps // 1000}k steps"],
            ["Gradient-norm clip", f"{agent.max_grad_norm:g}"]]


def ppo_rows(agent, cfg) -> list[list[str]]:
    """PPO's own hyperparameters, read from the agent so defaults are included."""
    eps_exp = round(math.log10(agent.opt.defaults["eps"]))      # Adam's eps is a power of ten (1e-5)
    return [["Optimizer", f"{type(agent.opt).__name__} ($\\epsilon = 10^{{{eps_exp}}}$)"],
            ["Learning rate (constant)", f"{agent.lr:g}"],
            ["Discount $\\gamma$", f"{agent.gamma:g}"],
            ["GAE $\\lambda$", f"{agent.gae_lambda:g}"],
            ["Parallel environments", f"{cfg.num_envs}"],
            ["Rollout length per environment", f"{agent.rollout_len}"],
            ["Epochs per rollout", f"{agent.epochs}"],
            ["Minibatches per epoch",
             f"{agent.minibatches} $\\times$ {cfg.num_envs * agent.rollout_len // agent.minibatches} transitions"],
            ["Clip range $\\epsilon$", f"{agent.clip_eps:g}"],
            ["Entropy coefficient", f"{agent.ent_coef:g}"],
            ["Value-loss coefficient", f"{agent.vf_coef:g}"],
            ["Value targets divided by", f"{agent.value_scale:g}"],
            ["Advantage normalization", "per minibatch" if agent.norm_adv else "none"],
            ["Gradient-norm clip (each network)", f"{agent.max_grad_norm:g}"]]

def sac_rows(agent, cfg) -> list[list[str]]:
    """Discrete SAC's own hyperparameters, read from the agent so defaults are included."""
    return [["Optimizer (actor and critics)", type(agent.actor_opt).__name__],
            ["Actor learning rate (constant)", f"{agent.actor_lr:g}"],
            ["Critic learning rate (constant)", f"{agent.critic_lr:g}"],
            ["Discount $\\gamma$", f"{agent.gamma:g}"],
            ["Entropy coefficient $\\alpha$ (fixed)", f"{agent.alpha:g}"],
            ["Target-critic update $\\tau$", f"{agent.tau:g}"],
            ["Replay buffer", f"{agent.buffer_size:,} transitions"],
            ["Batch size", f"{agent.batch_size}"],
            ["Updates start after", f"{agent.learning_starts:,} transitions"],
            ["Parallel environments", f"{cfg.num_envs}"],
            ["Gradient updates per step of all environments", f"{agent.updates_per_step}"]]

# Each algorithm's own rows, keyed by --algo
HPARAM_ROWS = {"pqn": pqn_rows,
               "ppo": ppo_rows,
               "sac": sac_rows}
# Config fields the main grid varies on purpose; every other field must match across runs
VARIED = {"name", "out_dir", "network", "augment", "seed", "reinit_per_task"}


def hyperparameters_table(root: str, algo: str = "pqn") -> str:
    """
    The main grid's hyperparameters, read from what ran: every run's saved config.yaml
    and the agent that config builds, so defaults the YAML leaves out (epsilon start,
    gradient clip, optimizer) appear too. Stops if the runs differ in any setting
    other than the ones the grid varies, since one table could not describe them all.

    Args:
        root (str): folder of the main grid's runs.
        algo (str): a key of HPARAM_ROWS.

    Returns:
        str: the LaTeX source.
    """
    cfgs = [load_config(os.path.join(r, "config.yaml")) for r in find_runs(root)[0]]
    shared = [{k: v for k, v in asdict(c).items() if k not in VARIED} for c in cfgs]
    if any(s != shared[0] for s in shared):
        raise ValueError(f"runs under {root} differ in a shared setting; one table cannot describe them all")
    cfg = cfgs[0]
    agent = make_algorithm(cfg, SYMMETRIES[cfg.env_id], cfg.seed)
    seeds = sorted({c.seed for c in cfgs})
    yes = lambda b: "yes" if b else "no"

    rows = HPARAM_ROWS[algo](agent, cfg)
    rows += [[None],
             ["Hidden layers $\\times$ width", f"{cfg.n_layers} $\\times$ {cfg.hidden}"],
             ["LayerNorm", yes(cfg.layer_norm)],
             ["Activation", {"relu": "ReLU"}.get(cfg.activation, cfg.activation)],
             [None],
             ["Tasks", f"{cfg.n_tasks}"],
             ["Steps per task (all environments)", f"{cfg.steps_per_task:,}"],
             ["Action-swap probability per task", f"{cfg.swap_prob:g}"],
             ["Reward shaping varied per task", yes(cfg.change_reward)],
             ["Task-sequence seed", f"{cfg.task_seed}"],
             [None],
             ["Diagnostics and eval every", f"{cfg.diag_every:,} steps"],
             ["Greedy eval episodes", f"{cfg.eval_episodes}"],
             ["Diagnostic reference states", f"{cfg.diag_states} + mirror images"],
             ["Seeds", f"{seeds[0]}--{seeds[-1]}" if seeds == list(range(seeds[0], seeds[-1] + 1))
                       else ", ".join(map(str, seeds))]]

    caption = (f"{ALGO_NAMES[algo]} hyperparameters, shared by every condition and seed of the main grid "
               f"({len(cfgs)} runs). Read from the runs' saved configurations and the agent they build, "
               "so defaults the configuration file leaves out are included.")
    return table(rows, ["Value"], "Setting", caption, "tab:hyperparameters" + suffix(algo), wide=False)

def tasks_table(root: str) -> str:
    """
    Builds the table of the task sequence from the tasks.yaml every run saves, so it shows the
    tasks the runs actually trained on. Stops if two runs under root saw different tasks.

    Args:
        root (str): the main grid's results folder.

    Returns:
        str: the LaTeX table.
    """
    runs = [r for r in find_runs(root)[0] if os.path.exists(os.path.join(r, "tasks.yaml"))]
    if not runs:
        raise ValueError(f"no run under {root} saved a tasks.yaml")
    sequences = []
    for r in runs:
        with open(os.path.join(r, "tasks.yaml")) as f:
            sequences.append(yaml.safe_load(f)["tasks"])
    # Runs on different machines can differ in the last digit, so compare after rounding
    rounded = lambda seq: [(t["swap_actions"], {k: round(v, 9) for k, v in t["params"].items()},
                            {k: round(v, 9) for k, v in t["reward_weights"].items()}) for t in seq]
    if any(rounded(seq) != rounded(sequences[0]) for seq in sequences):
        raise ValueError(f"runs under {root} trained on different tasks; one table cannot describe them all")
    tasks = sequences[0]

    rows = []
    for t in tasks:
        p, w = t["params"], t["reward_weights"]
        rows.append([f"{t['task_id']}", f"{p['gravity']:.2f}", f"{p['masspole']:.3f}", f"{p['length']:.3f}",
                     f"{p['force_mag']:.2f}", f"{w.get('w_x', 0.0):.2f}", f"{w.get('w_theta', 0.0):.2f}",
                     "yes" if t["swap_actions"] else ""])
    swaps = [t["swap_actions"] for t in tasks]
    flips = [k for k in range(1, len(tasks)) if swaps[k] != swaps[k - 1]]
    window = sum(k >= 10 for k in flips)
    caption = (f"The {len(tasks)} tasks, read from the tasks file saved by each of the {len(runs)} runs "
               "(all identical). Gravity $g$ in m/s$^2$, pole mass $m$ in kg, pole half-length $\\ell$ in m, "
               "push force $F$ in N; cart mass 1 kg throughout. $w_x, w_\\theta$: reward weights. "
               "Swapped: the two actions are exchanged. Switching into or out of a swapped task is a flip: "
               f"{len(flips)} flips, {window} of them in tasks 10--19.")
    header = ["$g$", "$m$", "$\\ell$", "$F$", "$w_x$", "$w_\\theta$", "Swapped"]
    return compact_table(rows, header, "Task", caption, "tab:task_list")


def compact_table(rows: list[list[str]], header: list[str], first: str, caption: str, label: str) -> str:
    """
    A one-column booktabs table with one-line rows (no extra space between them), for
    long lists such as the task sequence.

    Args:
        rows (list): one list of cell strings per row.
        header (list): column headers after the first.
        first (str): header of the first column.
        caption (str): table caption.
        label (str): LaTeX label.

    Returns:
        str: the LaTeX source.
    """
    lines = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\begin{tabular}{r" + "r" * (len(header) - 1) + "c}", "\\toprule",
             " & ".join([first] + header) + " \\\\", "\\midrule"]
    lines += [" & ".join(row) + " \\\\" for row in rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"

def render_png(tex: str, wide: bool, png_path: str, dpi: int = 300) -> None:
    """
    Renders one table to a tightly cropped PNG: compiles it alone on a page as
    wide as the paper's text (7 in) or one column (3.3 in), rasterizes the page,
    and crops the white margin. The caption is kept without its "Table N:" label,
    since the number depends on where the table ends up.

    Args:
        tex (str): the table's LaTeX source, as written to the .tex file.
        wide (bool): full-width table (True) or one-column table (False).
        png_path (str): where to write the PNG.
        dpi (int): resolution of the PNG.

    Returns:
        None
    """
    width = 7.0 if wide else 3.3
    # A float can't sit alone on a page reliably, so pin it in place with [H] (float package)
    body = tex.replace("table*", "table").replace("[t]", "[H]")
    doc = ("\\documentclass{article}\n"
           f"\\usepackage[paperwidth={width + 0.4}in,paperheight=11in,margin=0.2in]{{geometry}}\n"
           "\\usepackage{booktabs}\n\\usepackage{float}\n\\pagestyle{empty}\n"
           # Caption text only: each PNG is compiled alone, so "Table 1:" would be wrong for most
           "\\makeatletter\\long\\def\\@makecaption#1#2{#2\\par\\vskip\\belowcaptionskip}\\makeatother\n"
           "\\begin{document}\n" + body + "\\end{document}\n")

    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "t.tex"), "w") as f:
            f.write(doc)
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "t.tex"],
                       cwd=tmp, check=True, capture_output=True)
        subprocess.run(["pdftoppm", "-png", "-r", str(dpi), "-singlefile", "t.pdf", "t"],
                       cwd=tmp, check=True, capture_output=True)

        # Crop to the ink, keeping a small white border
        img = Image.open(os.path.join(tmp, "t.png")).convert("RGB")
        left, top, right, bottom = ImageOps.invert(img.convert("L")).getbbox()
        pad = dpi // 15
        img.crop((left - pad, top - pad, right + pad, bottom + pad)).save(png_path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default="pqn", choices=list(ALGO_NAMES))
    p.add_argument("--root", default=None, help="default results/<algo>_main")
    p.add_argument("--blocks-root", default=None, help="default results/<algo>_blocks")
    p.add_argument("--out", default="paper/tables")
    a = p.parse_args()
    root = a.root or f"results/{a.algo}_main"
    blocks_root = a.blocks_root or f"results/{a.algo}_blocks"

    os.makedirs(a.out, exist_ok=True)
    can_render = all(shutil.which(tool) for tool in ["pdflatex", "pdftoppm"])
    if not can_render:
        print("warning: pdflatex or pdftoppm not found; writing .tex only, no PNGs")

    # (file name, LaTeX source, full width?); the blocks table only once its analysis exists
    tables = [("table_main", main_table(root, a.algo), True),
              ("table_diagnostics", diagnostics_table(root, a.algo), True)]

    if a.algo in HPARAM_ROWS and a.algo != "sac":
        tables.append(("table_hyperparameters", hyperparameters_table(root, a.algo), False))

    # The task sequence is shared by every algorithm, so it is written once, from PQN's runs
    if a.algo == "pqn":
        tables.append(("table_tasks", tasks_table(root), False))

    if os.path.exists(os.path.join(blocks_root, "blocks_summary.csv")):
        tables.append(("table_blocks", blocks_table(blocks_root, a.algo), False))
    else:
        print(f"no {blocks_root}/blocks_summary.csv yet; blocks table skipped")

    for name, tex, wide in tables:
        name += suffix(a.algo)
        with open(os.path.join(a.out, f"{name}.tex"), "w") as f:
            f.write(tex)
        print(f"table: {os.path.join(a.out, name + '.tex')}")

        if can_render:
            render_png(tex, wide, os.path.join(a.out, f"{name}.png"))
            print(f"table: {os.path.join(a.out, name + '.png')}")


if __name__ == "__main__":
    main()