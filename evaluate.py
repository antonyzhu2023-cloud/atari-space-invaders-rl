"""
Final evaluation of trained agents (COMP813 final project).

Runs many full games per model and reports:
  * score      mean, std, median, min, max  (median matters: mothership kills
               are worth 200 points and give the distribution a long tail)
  * survival   mean frames per game
  * deaths     why each life was lost, classified from the screen

Death classification (Space Invaders). When a life is lost, the frame just
before it is inspected:
  aliens_reached_bottom   the alien block had descended next to the cannon
  enemy_bullet            everything else - the cannon was shot
The cannon's horizontal position at that moment is also recorded, which shows
whether the agent dies more often while pinned against a wall.

Outputs:
  results/final_eval.csv      one row per game
  results/final_deaths.csv    one row per lost life

Usage:
    python evaluate.py --models models/SpaceInvaders_ppo_s0_10M/best_model.zip
    python evaluate.py --models <a.zip> <b.zip> --labels PPO DQN --episodes 50
"""
import argparse
import csv
import os
import time

import numpy as np
from stable_baselines3 import DQN, PPO

from train import GAMES, build_env

# Space Invaders screen facts (same constants as baselines.py)
PLAYER_COLOR = np.array([50, 132, 50])
ENEMY_COLOR = np.array([134, 134, 29])
PLAYER_ROWS = slice(185, 195)
ALIEN_SEARCH = slice(30, 185)
ALIEN_ROW_MIN_PIXELS = 6      # a row of aliens is wide; a bullet is 1-2 px
ALIEN_DANGER_ROW = 150        # aliens this low are next to the cannon


def analyse_death(frame):
    """Classify one death from the frame just before it."""
    if frame is None:
        return "unknown", None
    enemy = np.all(frame[ALIEN_SEARCH] == ENEMY_COLOR, axis=-1)
    rows_with_block = np.nonzero(enemy.sum(axis=1) >= ALIEN_ROW_MIN_PIXELS)[0]
    lowest_alien = (rows_with_block.max() + ALIEN_SEARCH.start
                    if rows_with_block.size else None)

    player = np.all(frame[PLAYER_ROWS] == PLAYER_COLOR, axis=-1)
    cols = np.nonzero(player)[1]
    player_x = float(cols.mean()) if cols.size else None

    if lowest_alien is not None and lowest_alien >= ALIEN_DANGER_ROW:
        return "aliens_reached_bottom", player_x
    return "enemy_bullet", player_x


def zone(player_x):
    if player_x is None:
        return "unknown"
    if player_x < 50:
        return "left"
    if player_x > 110:
        return "right"
    return "centre"


def evaluate_model(path, label, env_name, episodes, deterministic, seed):
    env = build_env(GAMES[env_name], n_envs=1, seed=seed,
                    monitor_dir=None, subproc=False, life_loss_terminal=False)
    # With life_loss_terminal off there is no mid-game auto-reset, so every
    # lost life shows up as a clean drop in the emulator's life counter.
    ale = env.get_attr("unwrapped")[0].ale

    algo = DQN if "dqn" in path.lower() else PPO
    model = algo.load(path, device="auto",
                      custom_objects={"learning_rate": 0.0,
                                      "lr_schedule": lambda _: 0.0,
                                      "clip_range": lambda _: 0.0})

    games, deaths = [], []
    obs = env.reset()
    t0 = time.time()

    while len(games) < episodes:
        # state the agent is about to act on - this is what explains an ending
        lives_before = ale.lives()
        frame_before = ale.getScreenRGB() if env_name == "SpaceInvaders" else None

        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, dones, infos = env.step(action)
        info = infos[0]
        ep = info.get("episode")           # present only when a full game ends

        if ep:
            # In Space Invaders the game also ends the moment the alien block
            # reaches the bottom, whatever lives are left - so record how the
            # game ended AND how many lives were still in hand.
            cause, px = analyse_death(frame_before)
            if lives_before > 1:
                cause = "aliens_reached_bottom"     # lives left: cannot be the
                                                    # last life running out
            games.append({"model": label, "game": len(games) + 1,
                          "score": ep["r"], "frames": ep["l"],
                          "end_cause": cause, "lives_left": lives_before - 1,
                          "deaths": sum(d["game"] == len(games) + 1
                                        and d["model"] == label for d in deaths)})
        elif ale.lives() < lives_before:
            cause, px = analyse_death(frame_before)
            deaths.append({"model": label, "game": len(games) + 1,
                           "cause": cause, "player_x": px, "zone": zone(px)})

    env.close()
    return games, deaths, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--env", choices=GAMES, default="SpaceInvaders")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20_000)
    ap.add_argument("--stochastic", action="store_true")
    args = ap.parse_args()

    labels = args.labels or [os.path.basename(os.path.dirname(m)) for m in args.models]
    if len(labels) != len(args.models):
        raise SystemExit("--labels must have one entry per model")

    os.makedirs("results", exist_ok=True)
    all_games, all_deaths = [], []

    print(f"{'model':<28}{'mean':>8}{'std':>8}{'median':>8}{'min':>7}{'max':>7}"
          f"{'frames':>9}{'time':>7}")
    print("-" * 82)
    for path, label in zip(args.models, labels):
        games, deaths, secs = evaluate_model(
            path, label, args.env, args.episodes,
            deterministic=not args.stochastic, seed=args.seed)
        s = np.array([g["score"] for g in games])
        f = np.array([g["frames"] for g in games])
        print(f"{label:<28}{s.mean():>8.1f}{s.std():>8.1f}{np.median(s):>8.1f}"
              f"{s.min():>7.0f}{s.max():>7.0f}{f.mean():>9.0f}{secs:>6.0f}s")
        all_games += games
        all_deaths += deaths

    with open(os.path.join("results", "final_eval.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "game", "score", "frames",
                                           "end_cause", "lives_left", "deaths"])
        w.writeheader()
        w.writerows(all_games)

    print(f"\n{'model':<28}{'games':>7}{'deaths/game':>13}"
          f"{'ended: invasion':>17}{'ended: out of lives':>21}{'lives left':>12}")
    print("-" * 98)
    for label in labels:
        g = [x for x in all_games if x["model"] == label]
        if not g:
            continue
        n = len(g)
        inv = sum(x["end_cause"] == "aliens_reached_bottom" for x in g)
        dpg = np.mean([x["deaths"] for x in g])
        left = np.mean([x["lives_left"] for x in g])
        print(f"{label:<28}{n:>7}{dpg:>13.2f}{inv/n:>16.0%}{(n-inv)/n:>21.0%}"
              f"{left:>12.2f}")

    if all_deaths:
        with open(os.path.join("results", "final_deaths.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["model", "game", "cause",
                                               "player_x", "zone"])
            w.writeheader()
            w.writerows(all_deaths)

        print(f"\n{'model':<28}{'deaths':>8}{'by bullet':>12}"
              f"{'aliens landed':>15}{'died at wall':>14}")
        print("-" * 77)
        for label in labels:
            d = [x for x in all_deaths if x["model"] == label]
            if not d:
                continue
            n = len(d)
            bullet = sum(x["cause"] == "enemy_bullet" for x in d)
            landed = sum(x["cause"] == "aliens_reached_bottom" for x in d)
            wall = sum(x["zone"] in ("left", "right") for x in d)
            print(f"{label:<28}{n:>8}{bullet/n:>11.0%}{landed/n:>15.0%}"
                  f"{wall/n:>14.0%}")

    print(f"\nSaved results/final_eval.csv"
          + (" and results/final_deaths.csv" if all_deaths else ""))


if __name__ == "__main__":
    main()
