"""
Compare the Lagrange multipliers of several runs (e.g. gradient vs PID update).

One panel per constraint (voltage, active power, reactive power), one line per
run, read from each run's step_log.jsonl.

Example:
    python -m analyze_results.plot_lambda_compare \
        "Gradient=results/pilot2_real/lagrangian/seed_1" \
        "PID=results/pilot2_real/lagrangian_pid/seed_1" \
        --lambda-max 10 --out figures/lambda_gradient_vs_pid.pdf
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Categorical slots 1-2 of the validated palette; dashes keep the runs apart
# without relying on color (orange is below 3:1 contrast on white).
STYLES = [("#257de0", "-"), ("#f47230", "--"), ("#00b894", "-."), ("#6a4ce2", ":")]
CONSTRAINTS = [("lambda_v", r"$\lambda_{voltage}$"),
               ("lambda_p", r"$\lambda_{ActivePower(P)}$"),
               ("lambda_q", r"$\lambda_{ReactivePower(Q)}$")]


def read_lambdas(run_dir):
    steps, values = [], {key: [] for key, _ in CONSTRAINTS}
    with open(Path(run_dir) / "step_log.jsonl") as file:
        for line in file:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            lagrangian = row.get("lagrangian") or {}
            if row.get("type") != "step_sample" or "lagrangian/lambda_v" not in lagrangian:
                continue
            steps.append(row["timestep"] / 1e6)
            for key, _ in CONSTRAINTS:
                values[key].append(lagrangian[f"lagrangian/{key}"])
    if not steps:
        raise ValueError(f"No Lagrange multipliers in {run_dir}/step_log.jsonl")
    return np.array(steps), {key: np.array(v) for key, v in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", metavar="LABEL=RUN_DIR")
    parser.add_argument("--lambda-max", type=float, default=None,
                        help="Draw the LAMBDA_MAX cap as a reference line.")
    parser.add_argument("--out", default="figures/lambda_compare.pdf")
    args = parser.parse_args()
    if len(args.runs) > len(STYLES):
        parser.error(f"At most {len(STYLES)} runs.")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    for (label, _, run_dir), (color, dash) in zip(
            (spec.partition("=") for spec in args.runs), STYLES):
        steps, values = read_lambdas(run_dir)
        for ax, (key, _) in zip(axes, CONSTRAINTS):
            # No end-of-line labels: the runs often end on the same value (e.g. at the cap).
            ax.plot(steps, values[key], color=color, linestyle=dash, linewidth=2, label=label)

    for ax, (_, title) in zip(axes, CONSTRAINTS):
        if args.lambda_max is not None:
            ax.axhline(args.lambda_max, color="#666666", linewidth=1, linestyle=":")
        ax.set_title(title)
        ax.set_xlabel("Training Steps (Millions)")
        ax.grid(True, alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(r"Penalty Multiplier Value ($\lambda$)")
    axes[0].legend(loc="lower right")
    fig.suptitle("Evolution of Lagrangian Multipliers: update rules compared")
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"Saved {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
