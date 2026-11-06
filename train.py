"""
Train a PPO or DQN agent on an Atari game (COMP813 final project).

Every run gets its own name, so experiments never overwrite each other:
    models/<run>/      checkpoints, best model (by evaluation score), final model
    logs/<run>/        TensorBoard curves + per-episode monitor CSVs

Hyperparameters follow the tuned Atari settings from RL Baselines3 Zoo
(Raffin, 2020), so results are comparable with published SB3 benchmarks.

Examples:
    python train.py --env SpaceInvaders --algo ppo --steps 1000000 --seed 0
    python train.py --env Riverraid     --algo ppo --steps 10000000 --seed 0
    python train.py --env SpaceInvaders --algo dqn --steps 2000000 --seed 0

Watch progress while it trains (in a second cmd window):
    tensorboard --logdir logs
"""
import argparse
import os
import time

import gymnasium as gym
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import (DummyVecEnv, SubprocVecEnv,
                                              VecFrameStack, VecTransposeImage)

from reward_wrappers import VecLifePenalty

GAMES = {"SpaceInvaders": "ALE/SpaceInvaders-v5",
         "Riverraid": "ALE/Riverraid-v5"}


def make_atari(game_id):
    """Factory that builds the raw game inside each worker process.

    ale_py is imported inside the factory because on Windows each worker is a
    fresh process, and the ALE games only exist once ale_py has been imported.
    frameskip=1 because SB3's AtariWrapper already repeats each action 4 frames.
    The v5 default of sticky actions (p=0.25, Machado et al. 2018) is kept.
    """
    def _factory(**kwargs):
        import ale_py  # noqa: F401
        return gym.make(game_id, frameskip=1, **kwargs)
    return _factory


def linear(start):
    """Learning-rate / clip-range schedule that decays linearly to 0."""
    return lambda progress_remaining: progress_remaining * start


def build_env(game_id, n_envs, seed, monitor_dir, subproc, reward="default",
              life_penalty=1.0, life_loss_terminal=True):
    """Standard Atari preprocessing: 84x84 grayscale, frame skip 4, 4-frame stack.

    `reward` shapes the TRAINING signal only (see reward_wrappers.py). The
    Monitor inside make_atari_env sits below all shaping, so the scores used
    for evaluation are always the true game scores.

    `life_loss_terminal` ends an episode on every lost life, which helps the
    value function during training. Evaluation turns it off, so that a game
    runs start to finish and each lost life can be observed directly.
    """
    env = make_atari_env(make_atari(game_id), n_envs=n_envs, seed=seed,
                         monitor_dir=monitor_dir,
                         wrapper_kwargs={"clip_reward": reward != "noclip",
                                         "terminal_on_life_loss": life_loss_terminal},
                         vec_env_cls=SubprocVecEnv if subproc else DummyVecEnv)
    if reward == "lifepenalty":
        env = VecLifePenalty(env, penalty=life_penalty)
    # the image transpose is applied here rather than left to SB3, so that the
    # training and evaluation environments end up wrapped identically
    return VecTransposeImage(VecFrameStack(env, n_stack=4))


def build_model(algo, env, seed, log_dir, buffer_size):
    if algo == "ppo":
        return PPO("CnnPolicy", env,
                   n_steps=128, n_epochs=4, batch_size=256,
                   learning_rate=linear(2.5e-4), clip_range=linear(0.1),
                   ent_coef=0.01, vf_coef=0.5,
                   tensorboard_log=log_dir, seed=seed, verbose=0)
    # DQN: optimize_memory_usage stores each frame once, roughly halving RAM use
    return DQN("CnnPolicy", env,
               buffer_size=buffer_size, learning_starts=100_000,
               learning_rate=1e-4, batch_size=32, gamma=0.99,
               train_freq=4, gradient_steps=1, target_update_interval=1000,
               exploration_fraction=0.1, exploration_final_eps=0.01,
               optimize_memory_usage=True,
               replay_buffer_kwargs=dict(handle_timeout_termination=False),
               tensorboard_log=log_dir, seed=seed, verbose=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=GAMES, default="SpaceInvaders")
    ap.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=8, help="parallel games (PPO)")
    ap.add_argument("--buffer", type=int, default=100_000, help="DQN replay size")
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--reward", choices=["default", "noclip", "lifepenalty"],
                    default="default", help="training reward shaping")
    ap.add_argument("--life-penalty", type=float, default=1.0)
    ap.add_argument("--tag", default="", help="optional label for this run")
    args = ap.parse_args()

    run = f"{args.env}_{args.algo}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    model_dir = os.path.join("models", run)
    log_dir = os.path.join("logs", run)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    game_id = GAMES[args.env]

    # DQN learns from one game at a time; PPO collects from several in parallel
    n_envs = args.n_envs if args.algo == "ppo" else 1
    env = build_env(game_id, n_envs, args.seed,
                    os.path.join(log_dir, "train_monitor"), subproc=n_envs > 1,
                    reward=args.reward, life_penalty=args.life_penalty)
    # the evaluation environment is never shaped, so every variant is scored
    # on the same thing: the real game score
    eval_env = build_env(game_id, 1, args.seed + 10_000,
                         os.path.join(log_dir, "eval_monitor"), subproc=False)

    model = build_model(args.algo, env, args.seed, log_dir, args.buffer)

    # callback frequencies count calls per environment, hence the division
    callbacks = [
        EvalCallback(eval_env, n_eval_episodes=10, deterministic=True,
                     eval_freq=max(args.eval_every // n_envs, 1),
                     best_model_save_path=model_dir, log_path=log_dir),
        CheckpointCallback(save_freq=max(1_000_000 // n_envs, 1),
                           save_path=model_dir, name_prefix="ckpt"),
    ]

    print(f"Run      : {run}")
    print(f"Device   : {model.device}")
    print(f"Steps    : {args.steps:,}  ({n_envs} parallel games)")
    print(f"Eval     : every {args.eval_every:,} steps, 10 full games")
    print(f"Reward   : {args.reward}"
          + (f" (penalty {args.life_penalty})" if args.reward == "lifepenalty" else ""))
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=callbacks,
                tb_log_name="tb", progress_bar=True)
    model.save(os.path.join(model_dir, "final"))
    env.close()
    eval_env.close()
    print(f"\nFinished in {(time.time()-t0)/60:.1f} min")
    print(f"Best model : {os.path.join(model_dir, 'best_model.zip')}")
    print(f"Evaluations: {os.path.join(log_dir, 'evaluations.npz')}")


if __name__ == "__main__":  # required on Windows for multiprocessing
    main()
