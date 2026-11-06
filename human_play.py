"""
Play the game yourself, under the same conditions as the agent
(COMP813 final project).

This produces a HUMAN baseline for the report, measured on the same machine,
the same environment and - importantly - the same visual pipeline as the
trained agents.

Why this does not use gymnasium's play():
    The Atari 2600 drew small objects such as enemy bullets on alternate
    frames, relying on screen persistence to make them look continuous. The
    agent never loses them, because SB3's AtariWrapper takes the pixel-wise
    maximum of each pair of frames (MaxAndSkip, as introduced by Mnih et al.
    2015). gymnasium's play() shows only the last frame of every 4, so enemy
    bullets are frequently invisible to a human player. Measured over 800
    frames, max-pooling recovers ~15k pixels that single-frame rendering drops.

    This loop therefore mirrors the agent exactly: frameskip=1, each action
    repeated for 4 frames, and the display shows the maximum of each
    consecutive pair of frames. One decision per 4 game frames = 15 decisions
    per second, the same rate the agent acts at, with the game running at its
    original 60 frames per second.

Controls (Space Invaders):
    Left / Right arrows  (or A / D)   move
    Space                             fire
    arrow + Space                     move while firing
    Esc or window close               quit

Usage:
    python human_play.py
    python human_play.py --games 5
    python human_play.py --zoom 4
    python human_play.py --no-maxpool     # see what the old version showed

Scores are appended to results/human_baseline.csv.
"""
import argparse
import csv
import os

import ale_py  # noqa: F401  (import registers the ALE/* environments)
import gymnasium as gym
import numpy as np
import pygame

from train import GAMES

FRAME_SKIP = 4          # game frames per decision, same as the agent
GAME_FPS = 60           # the original Atari frame rate

# Space Invaders actions: 0 NOOP, 1 FIRE, 2 RIGHT, 3 LEFT, 4 RIGHTFIRE, 5 LEFTFIRE
SI_KEYS = {
    (pygame.K_SPACE,): 1,
    (pygame.K_RIGHT,): 2, (pygame.K_d,): 2,
    (pygame.K_LEFT,): 3, (pygame.K_a,): 3,
    (pygame.K_RIGHT, pygame.K_SPACE): 4, (pygame.K_d, pygame.K_SPACE): 4,
    (pygame.K_LEFT, pygame.K_SPACE): 5, (pygame.K_a, pygame.K_SPACE): 5,
}
# River Raid: 18 actions; only the ones a player needs are mapped
RR_KEYS = {
    (pygame.K_SPACE,): 1,
    (pygame.K_UP,): 2, (pygame.K_w,): 2,
    (pygame.K_RIGHT,): 3, (pygame.K_d,): 3,
    (pygame.K_LEFT,): 4, (pygame.K_a,): 4,
    (pygame.K_DOWN,): 5, (pygame.K_s,): 5,
    (pygame.K_RIGHT, pygame.K_SPACE): 11, (pygame.K_d, pygame.K_SPACE): 11,
    (pygame.K_LEFT, pygame.K_SPACE): 12, (pygame.K_a, pygame.K_SPACE): 12,
}


def to_surface(frame, size):
    """Frame -> pygame surface, with the 2:1 pixel aspect ratio corrected."""
    wide = np.repeat(frame, 2, axis=1)          # 160 px wide -> 320 px
    surf = pygame.surfarray.make_surface(wide.swapaxes(0, 1))
    return pygame.transform.scale(surf, size)


def append_row(path, env_id, episode, score, frames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["env", "agent", "episode", "score", "frames"])
        w.writerow([env_id, "human", episode, score, frames])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=GAMES, default="SpaceInvaders")
    ap.add_argument("--games", type=int, default=5, help="games before quitting")
    ap.add_argument("--zoom", type=float, default=3.0)
    ap.add_argument("--no-maxpool", action="store_true",
                    help="show single frames (enemy bullets become hard to see)")
    args = ap.parse_args()

    env_id = GAMES[args.env]
    keys_to_action = SI_KEYS if args.env == "SpaceInvaders" else RR_KEYS
    relevant = set(k for combo in keys_to_action for k in combo)
    # keys are looked up as a sorted tuple, so store them that way
    keys_to_action = {tuple(sorted(k)): a for k, a in keys_to_action.items()}

    env = gym.make(env_id, frameskip=1, render_mode="rgb_array")
    obs, info = env.reset(seed=None)

    pygame.init()
    size = (int(320 * args.zoom), int(210 * args.zoom))
    screen = pygame.display.set_mode(size)
    pygame.display.set_caption(f"{env_id} - human play")
    clock = pygame.time.Clock()

    print(__doc__.split("Usage:")[0])
    print(f"{FRAME_SKIP} game frames per decision "
          f"= {GAME_FPS // FRAME_SKIP} decisions/second (same as the agent)")
    print(f"Playing {env_id}, {args.games} games. Esc to stop early.\n")

    out_path = os.path.join("results", "human_baseline.csv")
    pressed, scores = [], []
    score, frames, prev_frame = 0.0, 0, None
    running = True

    while running and len(scores) < args.games:
        # ---- read the keyboard once per decision ---------------------------
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in relevant and event.key not in pressed:
                    pressed.append(event.key)
            elif event.type == pygame.KEYUP and event.key in pressed:
                pressed.remove(event.key)
        action = keys_to_action.get(tuple(sorted(pressed)), 0)   # 0 = NOOP

        # ---- repeat that action for 4 frames, showing every frame ----------
        for _ in range(FRAME_SKIP):
            obs, reward, term, trunc, info = env.step(action)
            score += reward
            frames += 1

            frame = env.render()
            if args.no_maxpool or prev_frame is None:
                shown = frame
            else:
                shown = np.maximum(frame, prev_frame)   # recover flickering sprites
            prev_frame = frame

            screen.blit(to_surface(shown, size), (0, 0))
            pygame.display.flip()
            clock.tick(GAME_FPS)

            if term or trunc:
                scores.append(score)
                print(f"Game {len(scores)}: score = {score:.0f}  ({frames} frames)")
                append_row(out_path, env_id, len(scores), score, frames)
                score, frames, prev_frame = 0.0, 0, None
                obs, info = env.reset()
                break

    env.close()
    pygame.quit()
    if scores:
        arr = np.array(scores)
        print(f"\nHuman baseline over {len(arr)} games: "
              f"{arr.mean():.1f} +/- {arr.std():.1f}")
        print(f"Saved to {out_path}")
    else:
        print("\nNo completed games recorded.")


if __name__ == "__main__":
    main()
