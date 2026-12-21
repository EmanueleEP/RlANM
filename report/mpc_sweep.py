"""MPC with forecasts from past data: test reward and line cost vs the history used.

Run from gym-anm-exp with the project venv:
    python ../report/mpc_sweep.py
"""

import glob
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results")
OUT = Path(__file__).resolve().parent / "figure"
DATASETS = [("real_profiles", "DEI"), ("simbench_profiles", "SimBench")]
# (policy, label, color, marker, steps of history per unit of the sweep parameter)
MODES = [("window", "Mean of the last H steps", "#257de0", "o", 1),
         ("daily", "Same time, previous D days", "#f47230", "s", 96),
         ("weekday", "Same time and weekday, previous D weeks", "#00b894", "^", 672)]
RL = {"real_profiles": [("Lag. PID", "pilot6/real_profiles/lagrangian_pid/seed_*"),
                        ("Lag. gradient", "pilot6/real_profiles/lagrangian/seed_*")],
      "simbench_profiles": [("Lag. PID", "pilot7/simbench_profiles/lagrangian_pid/seed_*"),
                            ("Lag. gradient", "pilot7/simbench_profiles/lagrangian/seed_*"),
                            ("PPO", "pilot7/simbench_profiles/original/seed_*")]}  # PPO: table only, off scale
P_LIMIT = 0.5

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False, "savefig.bbox": "tight",
})


def metrics(pattern):
    episodes = []
    for path in sorted(glob.glob(str(RESULTS / pattern / "evaluation/eval_results.json"))):
        episodes += json.load(open(path))["episodes"]
    if not episodes:
        return None
    return {"reward": np.mean([e["reward"] for e in episodes]),
            "cost_p": np.mean([e["p_constraint_cost_mean"] for e in episodes]),
            "viol": 100 * np.mean([e["any_violation_frac"] for e in episodes]),
            "mae": np.sum(episodes[0].get("forecast_mae_mw", [np.nan]))}


def sweep(dataset, policy):
    points = []
    for run in glob.glob(str(RESULTS / "mpc" / dataset / f"{policy}_*_N32")):
        match = re.fullmatch(rf"{policy}_[HD](\d+)_N32", Path(run).name)
        if match and (m := metrics(Path(run).relative_to(RESULTS))):
            points.append((int(match.group(1)), m))
    if policy == "window" and (base := metrics(f"mpc/{dataset}/constant_N32")):
        points.append((1, base))  # H = 1 is the constant forecast
    return sorted(points, key=lambda p: p[0])


def figure():
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True)
    for col, (dataset, title) in enumerate(DATASETS):
        refs = [("MPC perfect", metrics(f"mpc/{dataset}/perfect_N32"), "0.2", "--")]
        refs += [(label, metrics(pattern), "#982A22", ls)
                 for (label, pattern), ls in zip(RL.get(dataset, []), (":", "-."))]
        for row, (key, ylabel) in enumerate((("reward", "Test reward (closer to 0 is better)"),
                                              ("cost_p", r"Mean line cost $\bar c_P$"))):
            ax = axes[row, col]
            for policy, label, color, marker, steps in MODES:
                points = sweep(dataset, policy)
                if not points:
                    continue
                x = [n * steps / 96 for n, _ in points]
                y = [m[key] for _, m in points]
                ax.plot(x, y, color=color, marker=marker, markersize=6, linewidth=2, label=label)
                ends = [0, len(points) - 1]
                for (n, _), xi, yi in [(points[i], x[i], y[i]) for i in ends]:
                    ax.annotate(f"{'H' if policy == 'window' else 'D'}={n}", (xi, yi), fontsize=7,
                                textcoords="offset points", xytext=(4, 4), color="0.3")
            for label, m, color, ls in refs:
                if m:
                    ax.axhline(m[key], color=color, linestyle=ls, linewidth=1.2)
                    ax.annotate(label, (1, m[key]), xycoords=("axes fraction", "data"), fontsize=8,
                                ha="right", va="bottom", color="0.2")
            if key == "cost_p":
                ax.axhline(P_LIMIT, color="0.5", linewidth=1)
                ax.annotate("limit $d_P = 0.5$", (0, P_LIMIT), xycoords=("axes fraction", "data"),
                            fontsize=8, va="bottom", color="0.3")
            ax.set_xscale("log")
            if row == 0:
                ax.set_title(f"{title} profiles (test)")
            if col == 0:
                ax.set_ylabel(ylabel)
        axes[1, col].set_xlabel("Past data used by the forecast (days, log scale)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"mpc_sweep.{ext}", dpi=200)


def table():
    names = ["perfect_N32", "constant_N32"] + [f"{p}_{n}_N32" for p, n in (
        ("window", "H4"), ("window", "H32"), ("daily", "D3"), ("weekday", "D3"))]
    names += ["perfect_K3_N32", "perfect_K5_N32", "perfect_K10_N32",
              "daily_D3_K3_N32", "daily_D3_K5_N32", "daily_D3_K10_N32"]
    for dataset, title in DATASETS:
        print(f"\n{title}: {'variant':18s} {'reward':>8s} {'viol %':>7s} {'c_P':>5s} {'MAE MW':>7s}")
        for name in names:
            if m := metrics(f"mpc/{dataset}/{name}"):
                print(f"{'':{len(title) + 2}s}{name:18s} {m['reward']:8.0f} {m['viol']:7.1f} "
                      f"{m['cost_p']:5.2f} {m['mae']:7.1f}")
        for label, pattern in RL.get(dataset, []):
            m = metrics(pattern)
            print(f"{'':{len(title) + 2}s}{label:18s} {m['reward']:8.0f} {m['viol']:7.1f} {m['cost_p']:5.2f}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    figure()
    table()
    print(f"\nFigure in {OUT / 'mpc_sweep.png'}")
