"""
Evaluate an MPC policy on external (real) profiles with the same episodes and
metrics as analyze_results.evaluate, so that MPC and RL results are comparable.

`perfect` reads the future loads and generation from the profile bank installed
by rl_agents.profiles, or uses the upstream MPCAgentPerfect on ANM6Easy's
built-in daily profiles when no profile file is given; `constant` repeats the
current values; `window`, `daily` and `weekday` forecast from past values only
(see MPCAgentForecast), and --quantize K rounds any forecast to K levels.

Example:
    python -m mpc_policies.evaluate_mpc perfect \
        --profile-file '../../Datasets/processed/profiles_{split}.npz' \
        --split test -N 32 --safety-margin 0.96 --out results/mpc/perfect_N32
"""

import argparse
import os

import cvxpy as cp
import numpy as np
from gym_anm import MPCAgentConstant, MPCAgentPerfect
from gym_anm.agents.mpc import MPCAgent
from stable_baselines3.common.vec_env import DummyVecEnv

from analyze_results.evaluate import make_eval_env, run_episodes, print_summary, save_results
from rl_agents.hyperparameters import GAMMA, MAX_EVAL_EP_LENGTH, W_CURTAIL, W_SLACK_EXPORT, W_SLACK_IMPORT
from rl_agents.utils import get_training_config


class MPCAgentProfilePerfect(MPCAgent):
    """MPC with perfect forecasts taken from an external profile bank."""

    def forecast(self, env):
        bank = env.external_profile_bank
        scenario, timestep = env._external_profile_position
        length = bank.load_p_mw.shape[1]
        steps = (timestep + 1 + np.arange(self.planning_steps)) % length
        P_load_forecast = bank.load_p_mw[scenario, steps].T / self.baseMVA
        P_gen_forecast = bank.gen_p_max_mw[scenario, steps].T / self.baseMVA
        return P_load_forecast, P_gen_forecast


class MPCAgentForecast(MPCAgent):
    """MPC whose forecasts of loads and available generation use only past values.

    window:  flat forecast, mean of the last `window` steps (current one included);
    daily:   each future step is the mean of the same quarter-hour of the previous `days` days;
    weekday: as daily, but over the same weekday of the previous `days` weeks;
    perfect: the true future (useful with quantization).
    With `levels` > 0 every forecast is rounded to the nearest of `levels` values
    evenly spaced on [0, peak] of each device, a coarse "weather report" forecast.

    History comes from `calendar`: (row of each bank step in the history arrays,
    history values in MW). For the SimBench banks it is the full year, so that the
    previous days are the real calendar past; otherwise it is the bank itself.
    History is never taken past the current row and never wraps around.
    """

    def __init__(self, *args, method, calendar, peaks, levels=0, window=32, days=3, **kwargs):
        super().__init__(*args, **kwargs)
        self.method, self.levels, self.window, self.days = method, levels, window, days
        self.rows, self.history = calendar
        self.peaks = peaks
        self.errors = []

    def forecast(self, env):
        bank = env.external_profile_bank
        scenario, t = env._external_profile_position
        n_load, N = bank.load_p_mw.shape[2], self.planning_steps
        future = (t + 1 + np.arange(N)) % bank.load_p_mw.shape[1]
        true = np.concatenate([bank.load_p_mw[scenario, future],
                               bank.gen_p_max_mw[scenario, future]], axis=1)
        c = self.rows[t]
        if self.method == "perfect":
            f = true
        elif self.method == "window":
            f = np.repeat(self.history[max(0, c - self.window + 1):c + 1].mean(0)[None], N, axis=0)
        else:
            lag = STEPS_PER_DAY * (1 if self.method == "daily" else 7)
            src = c + 1 + np.arange(N)[:, None] - lag * np.arange(1, self.days + 1)[None, :]
            assert src.max() <= c, "forecast would use future values"
            f = np.empty_like(true)
            for k in range(N):
                ok = src[k][src[k] >= 0]
                f[k] = self.history[ok].mean(0) if len(ok) else self.history[c]
        if self.levels:
            step = self.peaks / (self.levels - 1)
            f = np.sign(f) * np.minimum(np.round(np.abs(f) / step) * step, self.peaks)
        self.errors.append(np.abs(f - true).mean(0))
        return f[:, :n_load].T / self.baseMVA, np.maximum(f[:, n_load:], 0.0).T / self.baseMVA


class LagrangianCostMixin:
    """Replace the MPC objective (cost of slack and non-renewable generation, so that
    exporting earns as much as importing costs) with the energy terms of the
    Lagrangian reward: curtailment, import and export, each with its W_* weight.
    The overload term lamb * cost_2 and all constraints are unchanged."""

    def _single_step_optimization_problem(self, P_load_forecast, P_gen_forecast, soc_prev):
        _, constraints, optim_vars, new_socs = super()._single_step_optimization_problem(
            P_load_forecast, P_gen_forecast, soc_prev)
        P_dev, P_branch = optim_vars["P_dev"], optim_vars["P_branch"]
        p_slack = P_dev[self.dev_id_mapping[self.slack_dev_id]]
        p_rer = cp.hstack([P_dev[self.dev_id_mapping[g]] for g in self.non_slack_gen_ids])
        overload = sum(cp.maximum(0, cp.abs(p) - self.safety_margin * rate)
                       for p, rate in zip(P_branch, self.branch_rate))
        obj = (W_SLACK_IMPORT * cp.pos(p_slack) + W_SLACK_EXPORT * cp.neg(p_slack)
               + W_CURTAIL * cp.sum(P_gen_forecast - p_rer) + self.lamb * overload)
        return obj, constraints, optim_vars, new_socs


def load_calendar(profile_file, split):
    """Return the forecast history of a split and the device peaks of the train split."""
    with np.load(profile_file.format(split=split)) as data:
        if "calendar_row" in data:
            rows = data["calendar_row"]
            history = np.concatenate([data["calendar_load_p_mw"], data["calendar_gen_p_max_mw"]], axis=1)
        else:
            if data["load_p_mw"].shape[0] != 1:
                raise ValueError("History forecasts need a bank with a single scenario")
            history = np.concatenate([data["load_p_mw"][0], data["gen_p_max_mw"][0]], axis=1)
            rows = np.arange(len(history))
    with np.load(profile_file.format(split="train")) as data:
        peaks = np.abs(np.concatenate([data["load_p_mw"][0], data["gen_p_max_mw"][0]], axis=1)).max(0)
    return (rows, history), peaks


POLICIES = {"constant": MPCAgentConstant, "perfect": MPCAgentProfilePerfect,
            "window": MPCAgentForecast, "daily": MPCAgentForecast, "weekday": MPCAgentForecast}
STEPS_PER_DAY = 96


def evaluate_mpc(policy, planning_steps, safety_margin, n_episodes, seed,
                 profile_file, split, eval_profile_seed=456,
                 env_id="Custom_ANM6Easy-v0", max_ep_length=MAX_EVAL_EP_LENGTH,
                 levels=0, window=32, days=3, lagrangian_cost=False):
    env_config = get_training_config()
    env = DummyVecEnv([make_eval_env(
        env_id, max_ep_length, env_config, eval_profile_seed,
        profile_file=profile_file, profile_split=split,
        battery_clip_penalty=0.0,
    )])
    base = env.envs[0].unwrapped
    agent_class = POLICIES[policy]
    if policy == "perfect" and profile_file is None:
        agent_class = MPCAgentPerfect
    extra = {}
    if policy in ("window", "daily", "weekday") or levels:
        if profile_file is None:
            raise ValueError("History and quantized forecasts need --profile-file")
        agent_class = MPCAgentForecast
        calendar, peaks = load_calendar(profile_file, split)
        extra = dict(method=policy, calendar=calendar, peaks=peaks, levels=levels,
                     window=window, days=days)
    if lagrangian_cost:
        agent_class = type(agent_class.__name__ + "LagrangianCost", (LagrangianCostMixin, agent_class), {})
    agent = agent_class(base.simulator, base.action_space, GAMMA,
                        safety_margin=safety_margin, planning_steps=planning_steps, **extra)
    low, high = base.action_space.low, base.action_space.high

    def act(obs, state):
        action = agent.act(base)
        # The wrapper stack expects actions normalized to [-1, 1].
        return (2.0 * (action - low) / (high - low) - 1.0)[None, :], state

    episodes = run_episodes(env, act, n_episodes, GAMMA, seed)
    env.close()
    if isinstance(agent, MPCAgentForecast):
        # Mean absolute forecast error over the horizon, per device (MW).
        episodes[0]["forecast_mae_mw"] = np.mean(agent.errors, axis=0).tolist()
    return episodes


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", choices=tuple(POLICIES))
    parser.add_argument("--profile-file", default=None,
                        help="NPZ/CSV profiles, {split} is replaced by --split "
                             "(default: ANM6Easy built-in profiles).")
    parser.add_argument("--split", default="test")
    parser.add_argument("--planning-steps", "-N", type=int, default=32)
    parser.add_argument("--safety-margin", type=float, default=0.96)
    parser.add_argument("--episodes", "-n", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=MAX_EVAL_EP_LENGTH,
                        help="Episode length (same default as RL evaluation).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Same meaning and default as analyze_results.evaluate.")
    parser.add_argument("--eval-profile-seed", type=int, default=456)
    parser.add_argument("--window", type=int, default=32, help="Steps averaged by `window`.")
    parser.add_argument("--days", type=int, default=3,
                        help="Past days (daily) or weeks (weekday) averaged.")
    parser.add_argument("--quantize", type=int, default=0, metavar="K",
                        help="Round forecasts to K levels on [0, peak] (0 = off).")
    parser.add_argument("--lagrangian-cost", action="store_true",
                        help="Use the energy cost of the Lagrangian reward (LagrangianCostMixin).")
    parser.add_argument("--out", required=True, help="Directory for evaluation/eval_results.json")
    return parser.parse_args()


def main():
    args = parse_args()
    label = f"MPC-{args.policy} N={args.planning_steps} beta={args.safety_margin}"
    if args.policy == "window":
        label += f" H={args.window}"
    elif args.policy in ("daily", "weekday"):
        label += f" D={args.days}"
    if args.quantize:
        label += f" K={args.quantize}"
    if args.lagrangian_cost:
        label += " lagrangian-cost"
    episodes = evaluate_mpc(
        args.policy, args.planning_steps, args.safety_margin, args.episodes, args.seed,
        os.path.abspath(os.path.expanduser(args.profile_file)) if args.profile_file else None,
        args.split,
        eval_profile_seed=args.eval_profile_seed, max_ep_length=args.max_steps,
        levels=args.quantize, window=args.window, days=args.days,
        lagrangian_cost=args.lagrangian_cost,
    )
    print_summary(episodes, label)
    if "forecast_mae_mw" in episodes[0]:
        print("Forecast MAE per device (MW):", np.round(episodes[0]["forecast_mae_mw"], 2))
    os.makedirs(args.out, exist_ok=True)
    save_results(episodes, args.out, label)


if __name__ == "__main__":
    main()
