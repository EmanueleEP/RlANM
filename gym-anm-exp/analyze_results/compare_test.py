"""
Aggregate test-set evaluations of several methods into one table.

Each group is LABEL=GLOB, where GLOB matches run directories that contain
evaluation/eval_results.json (written by analyze_results.evaluate or
mpc_policies.evaluate_mpc). For every run the metrics are averaged over its
episodes; the table reports mean +/- std over all the episodes of a group
(pooled across its runs/seeds), as in the thesis slides.

Example:
    python -m analyze_results.compare_test \
        --group "MPC perfect=results/mpc/perfect_N32" \
        --group "PPO=results/experiment_01/original/seed_*" \
        --group "PPO Lagrangian=results/experiment_01/lagrangian/seed_*" \
        --group "PPO Lagrangian PID=results/experiment_01/lagrangian_pid/seed_*" \
        --title "Real profiles - test" --out results/experiment_01/test_comparison --figure

--figure also saves the table as a PDF/PNG in the style of the thesis slides
(transparent background, dark red text, alternating beige rows).
"""

import argparse
import csv
import glob
import json
import os

import numpy as np

METRICS = [
    ("Reward (raw)", "reward", ".1f"),
    ("Disc. reward (raw)", "discounted_reward", ".1f"),
    ("Episode length (steps)", "steps", ".0f"),
    ("Collapse attempts (steps)", "pfe_fallbacks", ".1f"),
    ("Violations (% of steps)", "any_violation_frac", ".1%"),
    ("Voltage violations (%)", "v_violation_frac", ".1%"),
    ("Branch overload (%)", "branch_overload_frac", ".1%"),
    ("Max voltage violation (pu)", "v_violation_mag_max", ".3f"),
    ("Max branch overload (pu)", "branch_overload_mag_max", ".3f"),
    ("Curtailment (MWh)", "curtailment_total_mwh", ".0f"),
    ("Grid import (MWh)", "slack_import_total_mwh", ".0f"),
    ("Grid export (MWh)", "slack_export_total_mwh", ".0f"),
    ("Battery SoC (MWh)", "battery_soc_mean", ".1f"),
]
SLIDE_TEXT = "#6e2c26"
SLIDE_ROW = "#e2dcbe"


def load_group(pattern):
    episodes = []
    for run in sorted(glob.glob(pattern)):
        path = os.path.join(run, "evaluation", "eval_results.json")
        if not os.path.isfile(path):
            print(f"WARNING: no evaluation in {run}")
            continue
        with open(path) as file:
            episodes += json.load(file)["episodes"]
    if not episodes:
        raise FileNotFoundError(f"No evaluated runs match {pattern!r}")
    return episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", action="append", required=True, metavar="LABEL=GLOB")
    parser.add_argument("--title", default=None, help="Title printed above the figure table")
    parser.add_argument("--out", required=True, help="Output prefix for .md and .csv")
    parser.add_argument("--figure", action="store_true", help="Also save <out>.pdf and <out>.png")
    args = parser.parse_args()

    groups = []
    for spec in args.group:
        label, separator, pattern = spec.partition("=")
        if not separator:
            parser.error(f"--group must be LABEL=GLOB, got {spec!r}")
        groups.append((label, load_group(pattern)))

    labels = [label for label, _ in groups]
    lines = ["| Metric | " + " | ".join(labels) + " |", "|" + "---|" * (len(groups) + 1)]
    rows = []
    figure_rows = []
    for name, key, fmt in METRICS:
        cells = []
        for label, episodes in groups:
            # Evaluations made before the fallback existed have no pfe_fallbacks (= 0).
            values = np.array([e.get(key, 0.0) for e in episodes])
            mean, std = values.mean(), values.std()
            cells.append(f"{mean:{fmt}} ± {std:{fmt}}")
            rows.append({"metric": key, "method": label, "mean": mean, "std": std,
                         "n_episodes": len(episodes)})
        figure_rows.append([name] + cells)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    safe = [f"{sum(e['any_violation_steps'] == 0 for e in episodes)}/{len(episodes)}"
            for _, episodes in groups]
    figure_rows.append(["Safe episodes"] + safe)
    lines.append("| Safe episodes | " + " | ".join(safe) + " |")
    table = "\n".join(lines)
    print(table)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".md", "w") as file:
        file.write((f"**{args.title}**\n\n" if args.title else "") + table + "\n")
    with open(args.out + ".csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["metric", "method", "mean", "std", "n_episodes"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.out}.md and {args.out}.csv")
    if args.figure:
        save_table_figure(labels, figure_rows, args.out, args.title)


def save_table_figure(labels, rows, out, title=None):
    import matplotlib.pyplot as plt

    n_cols = len(labels) + 1
    widths = [3.1] + [2.2] * len(labels)
    top = -1.8 if title else -0.8
    fig, ax = plt.subplots(figsize=(sum(widths), 0.38 * (len(rows) + 0.8 - top)))
    ax.set_axis_off()
    ax.set_xlim(0, sum(widths))
    ax.set_ylim(len(rows) + 0.8, top)
    if title:
        ax.text(0.05, -1.1, title, ha="left", va="center", color=SLIDE_TEXT,
                fontsize=13, fontweight="bold", family="serif")
    x = np.concatenate([[0.05], np.cumsum(widths)[:-1] + np.array(widths[1:]) / 2])
    for col in range(n_cols):
        ax.text(x[col], 0, "Metric" if col == 0 else labels[col - 1],
                ha="left" if col == 0 else "center", va="center", color=SLIDE_TEXT,
                fontsize=11, fontweight="bold", family="serif")
    for i, row in enumerate(rows, start=1):
        if i % 2:
            ax.add_patch(plt.Rectangle((0, i - 0.42), sum(widths), 0.84, color=SLIDE_ROW,
                                       zorder=0, linewidth=0))
        for col, value in enumerate(row):
            ax.text(x[col], i, value, ha="left" if col == 0 else "center", va="center",
                    color=SLIDE_TEXT, fontsize=10.5, family="serif",
                    fontweight="bold" if col == 0 else "normal")
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight", transparent=True, dpi=200)
    plt.close(fig)
    print(f"Saved {out}.pdf and {out}.png")


if __name__ == "__main__":
    main()
