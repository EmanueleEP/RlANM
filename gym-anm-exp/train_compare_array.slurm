#!/bin/bash
#SBATCH --job-name=anm-seeds
#SBATCH --array=0-19%2
#SBATCH --output=slurm_logs/compare_%A_%a.out
#SBATCH --error=slurm_logs/compare_%A_%a.err
#SBATCH --partition=allgroups
#SBATCH --time=35:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

SEEDS=(1 12 123 1234 12345)
TASK_ID="${SLURM_ARRAY_TASK_ID}"
SEED_INDEX=$((TASK_ID % ${#SEEDS[@]}))
SEED="${SEEDS[$SEED_INDEX]}"

METHODS=(original lagrangian lagrangian_pid bcp)
METHOD="${METHODS[$((TASK_ID / ${#SEEDS[@]}))]}"

PROJECT_DIR="/home/paseemanue/Desktop/rl_tesi/RlANM/gym-anm-exp"
VENV_ACTIVATE="/home/paseemanue/Desktop/rl_tesi/project/bin/activate"
EXPERIMENT_ID="${EXPERIMENT_ID:-experiment_01}"
TRAIN_STEPS="${TRAIN_STEPS:-3000000}"
EVAL_FREQ="${EVAL_FREQ:-200000}"
EVAL_EPISODES="${EVAL_EPISODES:-3}"
# PROFILE_FILE=none trains on the built-in ANM6Easy profiles (as in the paper).
# Kept separate: the "}" of {split} would end a ${PROFILE_FILE:-...} expansion early.
DEFAULT_PROFILE_FILE="${PROJECT_DIR}/../../Datasets/processed/profiles_{split}.npz"
PROFILE_FILE="${PROFILE_FILE:-${DEFAULT_PROFILE_FILE}}"
PROFILE_ARGS=()
if [[ "${PROFILE_FILE}" != "none" ]]; then
    PROFILE_ARGS=(--profile-file "${PROFILE_FILE}")
fi
# TIME_FEATURES=1 appends sin/cos of time of day and weekday (profiles with a weekday only).
EXTRA_ARGS=()
if [[ "${TIME_FEATURES:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--time-features)
fi
# PENALTY_WEIGHTS="W_V W_P W_Q" sets the fixed weights of the bcp method.
if [[ -n "${PENALTY_WEIGHTS:-}" ]]; then
    read -ra WEIGHTS <<< "${PENALTY_WEIGHTS}"
    EXTRA_ARGS+=(--penalty-weights "${WEIGHTS[@]}")
fi
# W_SLACK_EXPORT sets the reward weight per MWh exported to the grid.
if [[ -n "${W_SLACK_EXPORT:-}" ]]; then
    EXTRA_ARGS+=(--w-slack-export "${W_SLACK_EXPORT}")
fi
RUN_DIR="${PROJECT_DIR}/results/${EXPERIMENT_ID}/${METHOD}/seed_${SEED}"

source "${VENV_ACTIVATE}"
cd "${PROJECT_DIR}"

# Avoid CPU oversubscription inside each independent training process.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

srun python -m rl_agents.train PPO \
    --seed "${SEED}" \
    --run-dir "${RUN_DIR}" \
    --steps "${TRAIN_STEPS}" \
    --eval-freq "${EVAL_FREQ}" \
    --eval-episodes "${EVAL_EPISODES}" \
    --step-log-every 5000 \
    --method "${METHOD}" \
    "${PROFILE_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
