"""Figures of the pilot report (pilot 6: gradient vs PID Lagrangian, 3 seeds).

Run from gym-anm-exp with the project venv:
    python ../report/make_figures.py
"""

import glob
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results")
OUT = Path(__file__).resolve().parent / "figure"
PROFILES = [("real_profiles", "Profili reali"), ("anm6easy_profiles", "Profili ANM6Easy")]
RULES = [("lagrangian", "Gradiente", "#2f4b7c", "-"), ("lagrangian_pid", "PID", "#982A22", "--")]
CONSTRAINTS = [("v", r"$\lambda_V$ (tensione)"), ("p", r"$\lambda_P$ (linee)"), ("q", r"$\lambda_Q$ (reattiva)")]
SLURM_JOBS = {"real_profiles": "5293377", "anm6easy_profiles": "5293378"}  # pilot 6 arrays
P_LIMIT = 0.5
LAMBDA_MAX = 10.0

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": False,
    "savefig.bbox": "tight",
})


def mean_band(ax, x, runs, color, dash, label):
    runs = np.array(runs)
    ax.plot(x, runs.mean(0), color=color, linestyle=dash, linewidth=1.6, label=label)
    ax.fill_between(x, runs.min(0), runs.max(0), color=color, alpha=0.15, linewidth=0)


def lambdas(run):
    steps, values = [], []
    for line in open(run / "step_log.jsonl"):
        if '"step_sample"' not in line:
            continue
        row = json.loads(line)
        lg = row.get("lagrangian") or {}
        if "lagrangian/lambda_v" in lg:
            steps.append(row["timestep"])
            values.append([lg[f"lagrangian/lambda_{k}"] for k, _ in CONSTRAINTS])
    return np.array(steps), np.array(values)


def fig_lambda():
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.2), sharex=True)
    grid = np.linspace(0, 5e5, 101)
    for row, (prof, prof_label) in zip(axes, PROFILES):
        for method, label, color, dash in RULES:
            runs = [lambdas(Path(r)) for r in sorted(glob.glob(str(RESULTS / "pilot6" / prof / method / "seed_*")))]
            for col, ax in enumerate(row):
                series = [np.interp(grid, s, v[:, col]) for s, v in runs]
                mean_band(ax, grid / 1e6, series, color, dash, label)
        for col, ax in enumerate(row):
            ax.axhline(LAMBDA_MAX, color="0.4", linewidth=0.8, linestyle=":")
            ax.set_ylim(0, LAMBDA_MAX * 1.08)
            if row is axes[0]:
                ax.set_title(CONSTRAINTS[col][1], fontsize=10)
        row[0].set_ylabel(f"{prof_label}\n" + r"$\lambda$")
    for ax in axes[1]:
        ax.set_xlabel("Passi di training (milioni)")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "lambda.pdf")


def fig_training_reward():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6))
    for ax, (prof, prof_label) in zip(axes, PROFILES):
        for method, label, color, dash in RULES:
            runs = []
            for r in sorted(glob.glob(str(RESULTS / "pilot6" / prof / method / "seed_*"))):
                data = np.genfromtxt(Path(r) / "monitors/session_0/train_0.monitor.csv",
                                     delimiter=",", skip_header=2)
                runs.append(data[:, 0] / 1e3)
            n = min(len(r) for r in runs)
            mean_band(ax, np.arange(1, n + 1), [r[:n] for r in runs], color, dash, label)
        ax.set_title(prof_label, fontsize=10)
        ax.set_xlabel("Episodio di training (5000 passi)")
    axes[0].set_ylabel(r"Return penalizzato ($\times 10^3$)")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "reward_training.pdf")


def fig_training_cost():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6), sharey=True)
    for ax, (prof, prof_label) in zip(axes, PROFILES):
        job = SLURM_JOBS[prof]
        for method, label, color, dash in RULES:
            tasks = (5, 6, 7) if method == "lagrangian" else (10, 11, 12)
            runs = []
            for task in tasks:
                text = (RESULTS / "pilot6" / "slurm_logs" / f"compare_{job}_{task}.out").read_text()
                costs = np.array([x.split() for x in re.findall(r"Avg costs:\s+\[([^\]]+)\]", text)], float)
                runs.append(costs[:, 1])
            n = min(len(r) for r in runs)
            mean_band(ax, np.arange(1, n + 1) * 2048 / 1e6, [r[:n] for r in runs], color, dash, label)
        ax.axhline(P_LIMIT, color="0.2", linewidth=0.9, linestyle=":")
        ax.text(0.5, P_LIMIT * 1.15, "limite $d_P = 0{,}5$", fontsize=8, color="0.2", ha="center")
        ax.set_yscale("log")
        ax.set_title(prof_label, fontsize=10)
        ax.set_xlabel("Passi di training (milioni)")
    axes[0].set_ylabel(r"Costo medio $\bar c^{\,P}$ per finestra")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "costo_training.pdf")


def test_metric(pattern, key):
    values = []
    for run in sorted(glob.glob(str(RESULTS / pattern))):
        values += [e[key] for e in json.load(open(Path(run) / "evaluation/eval_results.json"))["episodes"]]
    return np.mean(values), np.std(values)


def fig_test():
    methods = [("MPC\nperfect", "mpc/{p}/perfect_N32"), ("MPC\nconstant", "mpc/{p}/constant_N32"),
               ("PPO", "pilot5/{p}/original/seed_*"), ("PPO Lag.\ngradiente", "pilot6/{p}/lagrangian/seed_*"),
               ("PPO Lag.\nPID", "pilot6/{p}/lagrangian_pid/seed_*")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.8))
    x = np.arange(len(methods))
    for i, ((prof, prof_label), shade) in enumerate(zip(PROFILES, ("#982A22", "#c9a9a6"))):
        reward = [test_metric(pattern.format(p=prof), "reward") for _, pattern in methods]
        viol = [test_metric(pattern.format(p=prof), "any_violation_frac") for _, pattern in methods]
        offset = (i - 0.5) * 0.38
        axes[0].bar(x + offset, [-m for m, _ in reward], 0.36, color=shade, label=prof_label)
        axes[1].bar(x + offset, [100 * m for m, _ in viol], 0.36, color=shade, label=prof_label)
    axes[0].set_yscale("log")
    axes[0].set_ylim(50, 2e5)
    axes[0].set_ylabel("$-$Reward gym-anm (scala log)")
    axes[1].set_ylabel("Passi con violazioni (%)")
    axes[1].set_ylim(0, 105)
    for ax in axes:
        ax.set_xticks(x, [m for m, _ in methods], fontsize=8)
        ax.grid(axis="x", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "risultati_test.pdf")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_lambda()
    fig_training_reward()
    fig_training_cost()
    fig_test()
    print(f"Figures in {OUT}")
