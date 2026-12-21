"""
Main training script for RL agents on the BCP/ANM6Easy environment.

It supports:
    - PPO and SAC algorithms,
    - Lagrangian dual‑variable adaptation,
    - Standard penalty baseline,
    - BCP‑style energy‑only reward mode,
    - Step‑by‑step logging,
    - Checkpoint resumption.

All hyperparameters are imported from hyperparameters.py.
"""

import os
import numpy as np
import gymnasium as gym
import torch

from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.sac import SAC
from stable_baselines3.ppo import PPO

from .hyperparameters import (
    GAMMA,
    POLICY,
    EVAL_FREQ,
    N_EVAL_EPISODES,
    MAX_TRAINING_EP_LENGTH,
    MAX_EVAL_EP_LENGTH,
    TB_LOG_NAME,
    N_ENVS,
    STANDARD_PENALTY_W_V,
    STANDARD_PENALTY_W_P,
    STANDARD_PENALTY_W_Q,
    BATTERY_CLIP_PENALTY,
    PPO_ENT_COEF,
    BASE_DIR,
    TRAIN_STEPS as _DEFAULT_TRAIN_STEPS,
    V_TOLERANCE,
    PQ_LIMIT,
    Q_LIMIT,
    LAMBDA_LR,
    PEAK_WEIGHT,
    STANDARD_PENALTY_W_V,
    STANDARD_PENALTY_W_P,
    STANDARD_PENALTY_W_Q,
    PPO_LR_INITIAL,
    PPO_LR_FINAL,
    PPO_CLIP_INITIAL,
    PPO_CLIP_FINAL,
    PPO_TARGET_KL,
    SAC_LR,
    NORM_OBS,
    NORM_REWARD,
    CLIP_OBS,
    CLIP_REWARD,
    FORECAST_HORIZON_STEPS,
    TIME_FEATURES,
    PFE_TERMINATE_PENALTY,
    PFE_LAMBDA_STEPS,
    LAMBDA_MAX,
    LAMBDA_INIT_V,
    LAMBDA_INIT_P,
    LAMBDA_INIT_Q,
    PID_KP,
    PID_KI,
    PID_KD,
    PID_D_EMA,
    LAMBDA_UPDATE_STEPS,
    PFE_HORIZON_PENALTY,
)

from .callbacks import ProgressBarManager, EvalCallback
from .utils import (
    save_hyperparameters,
    parse_args,
    make_log_dirs,
    make_explicit_log_dir,
    make_env_with_profile_seed,
    get_training_config,
    configure_env,
    make_monitor_session,
    validate_training_method,
    resolve_new_training_method,
)
from .wrappers import (
    LagrangianWrapper,
    StandardPenaltyWrapper,
    TimeLimitWrapper,
    NormalizeActionWrapper,
    BatteryClipWrapper,
    PFETerminateWrapper,
    ForecastObsWrapper,
    TimeFeatureObsWrapper,
)
from .lambda_sync_callback import LambdaSyncCallback
from .exploration_callbacks import BatteryExplorationCallback
from .step_logger_callback import StepLoggerCallback


def _linear_schedule(initial_value: float, final_value: float = 0.0):
    """Linear schedule for learning rate or clip range."""
    initial_value = float(initial_value)
    final_value = float(final_value)

    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)

    return func


def _make_train_env_factory(
    env_id,
    monitor_dir,
    seed,
    max_ep_length,
    use_lagrangian,
    use_bcp_reward,
    lambda_init,
    lambda_lr,
    v_tolerance,
    pq_limit,
    q_limit,
    w_v,
    w_p,
    w_q,
    n_envs,
    env_config,
    battery_clip_penalty,
    forecast_horizon,
    pfe_penalty,
    pfe_lambda_steps,
    peak_weight,
    lambda_max,
    profile_file=None,
    profile_provider=None,
    profile_split="train",
    pid_gains=None,
    time_features=False,
):
    """
    Factory that creates a training environment for each parallel rank.
    The same wrapper stack is applied as during training.
    """
    def make_env(rank: int):
        def _init():
            env = make_env_with_profile_seed(
                env_id,
                profile_seed=seed + rank,
                profile_file=profile_file,
                profile_provider=profile_provider,
                profile_split=profile_split,
            )
            # BCP energy‑only base reward: used by both Lagrangian and BCP‑standard paths.
            configure_env(env, env_config, use_lagrangian_reward=use_lagrangian or use_bcp_reward)

            env = TimeLimitWrapper(env, max_episode_steps=max_ep_length)
            env = NormalizeActionWrapper(env)
            env = BatteryClipWrapper(env, clip_penalty_weight=battery_clip_penalty)

            if forecast_horizon and forecast_horizon > 0:
                env = ForecastObsWrapper(env, horizon_steps=forecast_horizon)
            if time_features:
                env = TimeFeatureObsWrapper(env)

            if use_lagrangian:
                effective_lr = 0.0 if (n_envs > 1) else lambda_lr
                env = LagrangianWrapper(
                    env,
                    v_tolerance=v_tolerance,
                    pq_limit=pq_limit,
                    q_limit=q_limit,
                    lambda_lr=effective_lr,
                    lambda_init=lambda_init,
                    n_envs=n_envs,
                    peak_weight=peak_weight,
                    lambda_max=lambda_max,
                    pid_gains=pid_gains,
                    pid_d_ema=PID_D_EMA,
                    update_every=LAMBDA_UPDATE_STEPS,
                )
            elif use_bcp_reward:
                # BCP energy‑only base + fixed penalty weights (no adaptive dual variables)
                env = StandardPenaltyWrapper(env, w_v=w_v, w_p=w_p, w_q=w_q)
            # original/custom: no penalty wrapper, but BatteryClipWrapper and
            # PFETerminateWrapper still add their penalties to the native reward.

            env = PFETerminateWrapper(
                env,
                penalty=pfe_penalty,
                lambda_steps=pfe_lambda_steps if use_lagrangian else 0.0,
                horizon_penalty=PFE_HORIZON_PENALTY,
            )
            env = Monitor(env, os.path.join(monitor_dir, f"train_{rank}.monitor.csv"))
            env.reset(seed=seed + rank)
            return env
        return _init
    return make_env


def _make_eval_env_factory(
    env_id,
    monitor_dir,
    seed,
    max_ep_length,
    env_config,
    forecast_horizon,
    pfe_penalty,
    eval_profile_seed: int = 456,
    profile_file=None,
    profile_provider=None,
    profile_split="validation",
    time_features=False,
):
    """Factory for evaluation environments – uses a different profile seed."""
    def make_env(rank: int):
        def _init():
            # Use the helper to create the environment
            env = make_env_with_profile_seed(
                env_id,
                profile_seed=eval_profile_seed,
                profile_file=profile_file,
                profile_provider=profile_provider,
                profile_split=profile_split,
            )
            configure_env(env, env_config)
            env = TimeLimitWrapper(env, max_episode_steps=max_ep_length)
            env = NormalizeActionWrapper(env)
            env = BatteryClipWrapper(env, clip_penalty_weight=0.0)
            if forecast_horizon and forecast_horizon > 0:
                env = ForecastObsWrapper(env, horizon_steps=forecast_horizon)
            if time_features:
                env = TimeFeatureObsWrapper(env)
            env = PFETerminateWrapper(env, penalty=pfe_penalty)
            env = Monitor(env, os.path.join(monitor_dir, f"eval_{rank}.monitor.csv"))
            env.reset(seed=seed + 1000 + rank)
            return env
        return _init
    return make_env


def main():
    args = parse_args()
    if args.path is not None:
        from .continue_training import main as resume_training
        return resume_training(args)

    # Algorithm selection 
    if args.agent == "PPO":
        ALGO = PPO
    elif args.agent == "SAC":
        ALGO = SAC
    else:
        raise ValueError(f"Agent not supported: {args.agent}")

    SEED = args.seed if args.seed is not None else 1
    method, env_id, use_lagrangian, use_bcp_reward = resolve_new_training_method(args)
    print(f"Training method: {method} (ENV_ID={env_id})")
    lambda_update = "pid" if method == "lagrangian_pid" else "gradient"
    pid_gains = (PID_KP, PID_KI, PID_KD) if lambda_update == "pid" else None
    time_features = args.time_features or TIME_FEATURES
    w_v, w_p, w_q = args.penalty_weights or (STANDARD_PENALTY_W_V, STANDARD_PENALTY_W_P, STANDARD_PENALTY_W_Q)

    # Override steps from CLI 
    train_steps = int(args.steps) if args.steps is not None else _DEFAULT_TRAIN_STEPS
    if args.steps is not None:
        print(f"TRAIN_STEPS overridden to: {train_steps}")

    eval_freq = args.eval_freq if args.eval_freq is not None else EVAL_FREQ
    n_eval_episodes = (
        args.eval_episodes if args.eval_episodes is not None else N_EVAL_EPISODES
    )
    profile_file = (
        os.path.abspath(os.path.expanduser(args.profile_file))
        if args.profile_file is not None else None
    )
    profile_provider = args.profile_provider
    profile_split = args.profile_split or "train"
    if args.eval_profile_file is not None or args.eval_profile_provider is not None:
        eval_profile_file = (
            os.path.abspath(os.path.expanduser(args.eval_profile_file))
            if args.eval_profile_file is not None else None
        )
        eval_profile_provider = args.eval_profile_provider
    else:
        eval_profile_file = profile_file
        eval_profile_provider = profile_provider
    eval_profile_split = args.eval_profile_split or "validation"

    if use_bcp_reward:
        print("BCP‑REWARD mode: energy‑only base + fixed penalty weights (no adaptive lambdas)")

    validate_training_method(env_id, use_lagrangian, use_bcp_reward)

    # Create log directories 
    if args.run_dir is not None:
        run_log_dir, tensorboard_log = make_explicit_log_dir(args.run_dir)
    else:
        run_log_dir, tensorboard_log = make_log_dirs(os.path.join(BASE_DIR, env_id))
    print(f"Log directory: {run_log_dir}")

    # Load previous lambda if resuming 
    agent_path  = os.path.join(run_log_dir, "best_model.zip")
    env_path    = os.path.join(run_log_dir, "training_vec_env")
    eval_file   = os.path.join(run_log_dir, "evaluations.npz")
    lambda_path = os.path.join(run_log_dir, "lambda_state.npy")
    continuing_training = os.path.exists(agent_path)

    lambda_init_value = np.array([LAMBDA_INIT_V, LAMBDA_INIT_P, LAMBDA_INIT_Q], dtype=np.float32)
    if use_lagrangian and continuing_training and os.path.exists(lambda_path):
        try:
            loaded = np.load(lambda_path).astype(np.float32)
            if loaded.shape == (3,):
                lambda_init_value = np.clip(loaded, 0.0, LAMBDA_MAX)
                print(f"Lambda restored from checkpoint: {lambda_init_value}")
            else:
                print(f"WARNING: lambda shape {loaded.shape} not expected, using defaults.")
        except Exception as e:
            print(f"WARNING: Could not load lambda: {e}. Using defaults.")

    env_config = get_training_config()
    if args.w_slack_export is not None:
        env_config["W_SLACK_EXPORT"] = args.w_slack_export

    # Save hyperparameters for this run (only if starting fresh) 
    if not continuing_training:
        save_hyperparameters(run_log_dir, {
            **env_config,
            "METHOD": method,
            "LAMBDA_UPDATE": lambda_update,
            "SEED": SEED,
            "ENV_ID": env_id,
            "LOG_DIR": run_log_dir,
            "TRAIN_STEPS": train_steps,
            "MAX_TRAINING_EP_LENGTH": MAX_TRAINING_EP_LENGTH,
            "EVAL_FREQ": eval_freq,
            "N_EVAL_EPISODES": n_eval_episodes,
            "TENSORBOARD_LOG": tensorboard_log,
            "TB_LOG_NAME": TB_LOG_NAME,
            "POLICY": POLICY,
            "ALGO": ALGO.__name__,
            "GAMMA": GAMMA,
            "MAX_EVAL_EP_LENGTH": MAX_EVAL_EP_LENGTH,
            "USE_LAGRANGIAN": use_lagrangian,
            "USE_BCP_REWARD": use_bcp_reward,
            "PROFILE_FILE": profile_file,
            "PROFILE_PROVIDER": profile_provider,
            "PROFILE_SPLIT": profile_split,
            "EVAL_PROFILE_FILE": eval_profile_file,
            "EVAL_PROFILE_PROVIDER": eval_profile_provider,
            "EVAL_PROFILE_SPLIT": eval_profile_split,
            "TIME_FEATURES": time_features,
            "PEAK_WEIGHT": PEAK_WEIGHT,
            "LAMBDA_LR": LAMBDA_LR,
            "Q_LIMIT": Q_LIMIT,
            "STANDARD_PENALTY_W_V": w_v,
            "STANDARD_PENALTY_W_P": w_p,
            "STANDARD_PENALTY_W_Q": w_q,
        })

    # Set random seed 
    set_random_seed(SEED)

    # Build environment factories 
    monitor_dir = make_monitor_session(run_log_dir)
    train_factory = _make_train_env_factory(
        env_id=env_id,
        monitor_dir=monitor_dir,
        seed=SEED,
        max_ep_length=MAX_TRAINING_EP_LENGTH,
        use_lagrangian=use_lagrangian,
        use_bcp_reward=use_bcp_reward,
        lambda_init=lambda_init_value,
        lambda_lr=LAMBDA_LR,
        v_tolerance=V_TOLERANCE,
        pq_limit=PQ_LIMIT,
        q_limit=Q_LIMIT,
        w_v=w_v,
        w_p=w_p,
        w_q=w_q,
        n_envs=N_ENVS,
        env_config=env_config,
        battery_clip_penalty=BATTERY_CLIP_PENALTY,
        forecast_horizon=FORECAST_HORIZON_STEPS,
        pfe_penalty=PFE_TERMINATE_PENALTY,
        pfe_lambda_steps=PFE_LAMBDA_STEPS if use_lagrangian else 0.0,
        peak_weight=PEAK_WEIGHT,
        lambda_max=LAMBDA_MAX,
        profile_file=profile_file,
        profile_provider=profile_provider,
        profile_split=profile_split,
        pid_gains=pid_gains,
        time_features=time_features,
    )
    eval_factory = _make_eval_env_factory(
        env_id=env_id,
        monitor_dir=monitor_dir,
        seed=SEED,
        max_ep_length=MAX_EVAL_EP_LENGTH,
        env_config=env_config,
        forecast_horizon=FORECAST_HORIZON_STEPS,
        pfe_penalty=PFE_TERMINATE_PENALTY,
        profile_file=eval_profile_file,
        profile_provider=eval_profile_provider,
        profile_split=eval_profile_split,
        time_features=time_features,
    )

    print("Creating environments...")
    train_env = DummyVecEnv([train_factory(rank=i) for i in range(N_ENVS)])
    eval_env = DummyVecEnv([eval_factory(rank=0)])

    # Normalization wrappers
    train_env = VecNormalize(
        train_env,
        gamma=GAMMA,
        training=True,
        norm_obs=NORM_OBS,
        norm_reward=NORM_REWARD,
        clip_obs=CLIP_OBS,
        clip_reward=CLIP_REWARD,
    )
    eval_env = VecNormalize(
        eval_env,
        gamma=GAMMA,
        training=False,
        norm_obs=NORM_OBS,
        norm_reward=False,
        clip_obs=CLIP_OBS,
    )
    print("Environments created.")

    # Load previous evaluation data if resuming
    old_data = None
    if continuing_training and os.path.exists(eval_file):
        with np.load(eval_file) as archive:
            old_data = {key: archive[key] for key in archive.files}
        print(f"Loaded {len(old_data['timesteps'])} previous evaluation checkpoints.")

    # Callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=run_log_dir,
        log_path=run_log_dir,
        eval_freq=eval_freq,
        deterministic=True,
        render=False,
        n_eval_episodes=n_eval_episodes,
        verbose=True,
    )
    if old_data is not None:
        eval_callback.restore_evaluations(old_data)

    callbacks = [eval_callback]

    # Lambda synchronization for multi‑env Lagrangian training
    if use_lagrangian and N_ENVS > 1:
        callbacks.append(
            LambdaSyncCallback(
                train_env,
                dual_lr=LAMBDA_LR,
                verbose=1,
                peak_weight=PEAK_WEIGHT,
            )
        )

    # Battery exploration monitor
    callbacks.append(BatteryExplorationCallback(verbose=1, battery_reward_scale=0.1))

    # Step‑by‑step JSONL logger (unless disabled)
    if not args.disable_step_log:
        step_log_path = os.path.join(run_log_dir, "step_log.jsonl")
        callbacks.append(
            StepLoggerCallback(
                step_log_path,
                log_observations=True,
                log_every=int(args.step_log_every),
            )
        )
        print(f"Step log will be written to: {os.path.abspath(step_log_path)}")

    # Model instantiation / loading
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if continuing_training:
        model = ALGO.load(agent_path, env=train_env, device=device)
        print("Model loaded from checkpoint.")
    else:
        if args.agent == "PPO":
            model = PPO(
                POLICY,
                train_env,
                gamma=GAMMA,
                verbose=1,
                tensorboard_log=tensorboard_log,
                device=device,
                learning_rate=_linear_schedule(PPO_LR_INITIAL, PPO_LR_FINAL),
                clip_range=_linear_schedule(PPO_CLIP_INITIAL, PPO_CLIP_FINAL),
                target_kl=PPO_TARGET_KL,
                ent_coef=PPO_ENT_COEF,
            )
        else:  # SAC
            model = SAC(
                POLICY,
                train_env,
                gamma=GAMMA,
                verbose=1,
                tensorboard_log=tensorboard_log,
                device=device,
                learning_rate=SAC_LR,
                ent_coef="auto",
            )

    # Training loop
    print(f"{'Resuming' if continuing_training else 'Starting'} training for {train_steps} steps...")
    with ProgressBarManager(train_steps) as pbar_callback:
        callbacks.append(pbar_callback)
        model.learn(
            total_timesteps=train_steps,
            tb_log_name=TB_LOG_NAME,
            callback=callbacks,
            reset_num_timesteps=not continuing_training,
        )
    print("Training completed.")

    final_model_path = os.path.join(run_log_dir, "final_model")
    final_env_path = os.path.join(run_log_dir, "final_vec_env")
    model.save(final_model_path)
    train_env.save(final_env_path)
    print(f"Final model saved to: {final_model_path}.zip")
    print(f"Final VecNormalize state saved to: {final_env_path}")

    # Save final lambda (if Lagrangian)
    if use_lagrangian:
        try:
            inner = train_env
            while hasattr(inner, "venv"):
                inner = inner.venv
            lambdas = []
            for env in getattr(inner, "envs", []):
                w = env
                while hasattr(w, "env"):
                    if isinstance(w, LagrangianWrapper):
                        lambdas.append(w.get_lambda())
                        break
                    w = w.env
            if lambdas:
                avg_lambda = np.mean(np.stack(lambdas, axis=0), axis=0)
                assert avg_lambda.shape == (3,)
                assert np.all(avg_lambda >= 0) and np.all(avg_lambda <= LAMBDA_MAX)
                # Backup old lambda if it exists
                if os.path.exists(lambda_path):
                    np.save(lambda_path.replace(".npy", "_backup.npy"), np.load(lambda_path))
                np.save(lambda_path, avg_lambda)
                print(f"Final lambda saved: {avg_lambda}")
        except Exception as e:
            print(f"WARNING: Could not save lambda: {e}")


if __name__ == "__main__":
    main()
    print("Done.")
