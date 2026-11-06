"""
Baseline agents for the COMP813 project.

  random  - picks a uniformly random action every step (lower bound)
  rule    - hand-written Space Invaders policy that reads the screen:
              * dodge any enemy bullet falling close to the ship
              * otherwise line up under the lowest alien and fire

Each agent is evaluated for many full games and the results are saved to
results/baselines.csv so they can be compared against the trained models.

Usage:
    python baselines.py                     # default: 30 games per agent/env
    python baselines.py --episodes 10       # quicker run
"""
import argparse
import csv
import os
import time

import ale_py  # noqa: F401  (import registers the ALE/* environments)
import gymnasium as gym
import numpy as np

# ---- Space Invaders screen facts (measured from the 210x160 RGB frame) ----
PLAYER_COLOR = np.array([50, 132, 50])      # the player's cannon
ENEMY_COLOR = np.array([134, 134, 29])      # aliens AND their falling bullets
PLAYER_ROWS = slice(185, 195)               # rows where the cannon sits
DANGER_ROWS = slice(150, 185)               # zone just above the cannon
ALIEN_ROWS = slice(30, 150)                 # where the aliens live
DANGER_HALF_WIDTH = 8                       # bullets this close (px) are threats

# Space Invaders action ids
NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE = range(6)


def _cols_of(region, color):
    """Column indices of every pixel in `region` matching `color`."""
    mask = np.all(region == color, axis=-1)
    return np.nonzero(mask)[1]


def rule_policy(frame):
    """Choose a Space Invaders action from a raw RGB frame."""
    player_cols = _cols_of(frame[PLAYER_ROWS], PLAYER_COLOR)
    if player_cols.size == 0:               # cannon not visible (e.g. respawn)
        return FIRE
    px = player_cols.mean()

    # 1. Dodge: enemy-coloured pixels just above the cannon are bullets.
    threat_cols = _cols_of(frame[DANGER_ROWS], ENEMY_COLOR)
    near = threat_cols[np.abs(threat_cols - px) <= DANGER_HALF_WIDTH]
    if near.size:
        go_left = near.mean() >= px         # move away from the bullet
        if px < 30:                         # pinned at the left wall
            go_left = False
        elif px > 130:                      # pinned at the right wall
            go_left = True
        return LEFTFIRE if go_left else RIGHTFIRE

    # 2. Attack: line up under the lowest alien, nearest one first.
    region = frame[ALIEN_ROWS]
    mask = np.all(region == ENEMY_COLOR, axis=-1)
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return FIRE
    lowest = rows.max()
    target_cols = cols[rows >= lowest - 8]  # aliens in the bottom row
    tx = target_cols[np.argmin(np.abs(target_cols - px))]
    if abs(tx - px) <= 2:
        return FIRE
    return RIGHTFIRE if tx > px else LEFTFIRE


def play_episode(env, policy, seed):
    """Play one full game. Returns score, lives lost and episode length."""
    obs, info = env.reset(seed=seed)
    lives = info.get("lives", env.unwrapped.ale.lives())
    start_lives, lost, score, steps, done = lives, 0, 0.0, 0, False
    while not done:
        action = policy(obs) if policy else env.action_space.sample()
        obs, reward, term, trunc, info = env.step(action)
        score += reward
        steps += 1
        now = info.get("lives", lives)
        if now < lives:
            lost += lives - now
        lives = now
        done = term or trunc
    return score, lost, steps, start_lives


def evaluate(env_id, agent, episodes, seed0=1000):
    env = gym.make(env_id)
    env.action_space.seed(seed0)
    policy = rule_policy if agent == "rule" else None
    rows = []
    for ep in range(episodes):
        score, lost, steps, start = play_episode(env, policy, seed0 + ep)
        rows.append({"env": env_id, "agent": agent, "episode": ep,
                     "score": score, "lives_lost": lost,
                     "start_lives": start, "steps": steps})
    env.close()
    return rows


def summarise(rows):
    s = np.array([r["score"] for r in rows])
    l = np.array([r["lives_lost"] for r in rows])
    n = np.array([r["steps"] for r in rows])
    return s.mean(), s.std(), l.mean(), n.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=30)
    args = ap.parse_args()

    jobs = [("ALE/SpaceInvaders-v5", "random"),
            ("ALE/SpaceInvaders-v5", "rule"),
            ("ALE/Riverraid-v5", "random")]   # rule agent is Space Invaders only

    os.makedirs("results", exist_ok=True)
    all_rows = []
    print(f"{'environment':<24}{'agent':<8}{'score (mean±std)':>20}"
          f"{'lives lost':>12}{'steps':>9}{'time':>8}")
    print("-" * 81)
    for env_id, agent in jobs:
        t0 = time.time()
        rows = evaluate(env_id, agent, args.episodes)
        m, sd, lost, steps = summarise(rows)
        print(f"{env_id:<24}{agent:<8}{m:>12.1f} ± {sd:<6.1f}"
              f"{lost:>12.2f}{steps:>9.0f}{time.time()-t0:>7.0f}s")
        all_rows += rows

    path = os.path.join("results", "baselines.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nSaved {len(all_rows)} episodes to {path}")


if __name__ == "__main__":
    main()
