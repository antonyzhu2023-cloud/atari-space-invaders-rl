"""
Watch a trained agent play (COMP813 final project).

Opens a game window and plays full games with a saved model, printing the
score of each game. Scores are full-game scores (all lives), the same measure
used in evaluation and in baselines.py.

Examples:
    python play.py --model models/SpaceInvaders_ppo_s0/best_model.zip
    python play.py --model models/SpaceInvaders_ppo_s0/ckpt_1000000_steps.zip --episodes 5
    python play.py --model models/Riverraid_ppo_s0/best_model.zip --env Riverraid
"""
import argparse

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack

from train import GAMES, make_atari


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to a saved .zip model")
    ap.add_argument("--env", choices=GAMES, default="SpaceInvaders")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--stochastic", action="store_true",
                    help="sample actions instead of always taking the best one")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--speed", type=float, default=1.0,
                    help="playback speed multiplier, e.g. 2 for double speed")
    args = ap.parse_args()

    # same preprocessing as training, but with a visible game window
    env = make_atari_env(make_atari(GAMES[args.env]), n_envs=1, seed=args.seed,
                         env_kwargs={"render_mode": "human"})
    env = VecFrameStack(env, n_stack=4)

    # the window is paced by the emulator's render_fps (60 = original speed);
    # this only changes playback, not the agent or the game itself
    env.get_attr("unwrapped")[0].metadata["render_fps"] = int(60 * args.speed)

    algo = DQN if "dqn" in args.model.lower() else PPO
    # the training schedules are not needed for playing; replace them so the
    # model loads cleanly regardless of how they were pickled
    model = algo.load(args.model, device="auto",
                      custom_objects={"learning_rate": 0.0,
                                      "lr_schedule": lambda _: 0.0,
                                      "clip_range": lambda _: 0.0})

    obs = env.reset()
    scores = []
    while len(scores) < args.episodes:
        action, _ = model.predict(obs, deterministic=not args.stochastic)
        obs, _, _, infos = env.step(action)
        ep = infos[0].get("episode")          # set only when the whole game ends
        if ep:
            scores.append(ep["r"])
            print(f"Game {len(scores)}: score = {ep['r']:.0f}   "
                  f"length = {ep['l']} frames")
    env.close()
    print(f"\nAverage over {len(scores)} games: {sum(scores)/len(scores):.1f}")


if __name__ == "__main__":
    main()
