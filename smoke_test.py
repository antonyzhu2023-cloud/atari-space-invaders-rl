"""
COMP813 Final Project - Environment smoke test.

Checks, in order:
  1. Python / PyTorch / GPU / memory
  2. Both Atari games load and a random agent can play one episode
  3. A short PPO training run works on the GPU with parallel game processes

Run inside the project's virtual environment:
    python smoke_test.py
"""
import os
import platform
import sys
import time

import gymnasium as gym
import numpy as np


def make_atari(game_id):
    """Return a factory that builds a raw Atari env inside each worker process.

    ale_py is imported inside the factory because on Windows every worker is a
    fresh process, and the ALE games are only registered once ale_py is imported.
    frameskip=1 because SB3's AtariWrapper already skips 4 frames itself.
    """
    def _factory(**kwargs):
        import ale_py  # noqa: F401  (import registers the ALE/* environments)
        return gym.make(game_id, frameskip=1, **kwargs)
    return _factory


def section(title):
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def check_system():
    section("1. System")
    import torch
    print(f"Python        : {sys.version.split()[0]}  ({platform.system()})")
    print(f"PyTorch       : {torch.__version__}")
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA available: {cuda_ok}")
    if cuda_ok:
        print(f"GPU           : {torch.cuda.get_device_name(0)}")
        # a tiny matrix multiply proves the GPU can actually run kernels
        x = torch.randn(1024, 1024, device="cuda")
        torch.cuda.synchronize()
        _ = (x @ x).sum().item()
        print("GPU compute   : OK")
    else:
        print("GPU           : NOT USABLE -> PyTorch is probably the CPU build")
    print(f"CPU cores     : {os.cpu_count()} logical")
    try:
        import psutil
        vm = psutil.virtual_memory()
        print(f"RAM           : {vm.available/1e9:.1f} GB free of {vm.total/1e9:.1f} GB")
        if vm.available < 6e9:
            print("WARNING       : less than 6 GB free - close other programs before training")
    except ImportError:
        print("RAM           : (install psutil to check)")
    return cuda_ok


def random_agent(game_id):
    import ale_py  # noqa: F401
    env = gym.make(game_id)
    obs, info = env.reset(seed=0)
    total, steps, done = 0.0, 0, False
    t0 = time.time()
    while not done:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        total += r
        steps += 1
        done = term or trunc
    env.close()
    return total, steps, time.time() - t0


def check_games():
    section("2. Atari games (random agent, one episode each)")
    for gid in ["ALE/SpaceInvaders-v5", "ALE/Riverraid-v5"]:
        score, steps, secs = random_agent(gid)
        print(f"{gid:<24} score={score:7.1f}  steps={steps:5d}  time={secs:5.1f}s")


def check_training(n_envs=8, timesteps=20_000):
    section(f"3. PPO training test ({n_envs} parallel games, {timesteps:,} steps)")
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_atari_env
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack

    env = make_atari_env(make_atari("ALE/SpaceInvaders-v5"), n_envs=n_envs,
                         seed=0, vec_env_cls=SubprocVecEnv)
    env = VecFrameStack(env, n_stack=4)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PPO("CnnPolicy", env, n_steps=128, batch_size=256, n_epochs=4,
                learning_rate=2.5e-4, clip_range=0.1, ent_coef=0.01,
                device=device, verbose=0, seed=0)

    t0 = time.time()
    model.learn(total_timesteps=timesteps)
    secs = time.time() - t0
    env.close()

    fps = timesteps / secs
    print(f"Device        : {model.device}")
    print(f"Time          : {secs:.1f}s")
    print(f"Speed         : {fps:,.0f} steps/second")
    print(f"Estimate      : 1M steps ~ {1e6/fps/60:.0f} min,  10M steps ~ {1e7/fps/3600:.1f} h")


if __name__ == "__main__":  # required on Windows for multiprocessing
    cuda_ok = check_system()
    check_games()
    check_training()
    section("RESULT")
    print("ALL CHECKS PASSED" + ("" if cuda_ok else "  (but training ran on CPU - fix PyTorch)"))
