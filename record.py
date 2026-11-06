"""
Record a trained agent playing, as an MP4 (COMP813 final project).

Frames are written straight to a file, so the result never depends on the
screen refresh rate and never drops frames - unlike screen-recording the live
window.

The agent acts once every 4 game frames (its training setting), so one captured
frame = one decision. The video is written at 15 fps, which is real time; raise
--fps for a faster clip to use in the demo video.

Examples:
    python record.py --model models/SpaceInvaders_ppo_s2_10M/best_model.zip
    python record.py --model models/SpaceInvaders_ppo_s0_3M_noclip/best_model.zip
    python record.py --model models/Riverraid_ppo_s0_10M/best_model.zip --env Riverraid
    python record.py --random --label "Random agent"

Files land in videos/ by default.
"""
import argparse
import os

import cv2
import numpy as np
from stable_baselines3 import DQN, PPO

from train import GAMES, build_env

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_text(img, lines, scale):
    """Write text lines in the top-left corner, outlined so they stay readable."""
    y = int(22 * scale / 3)
    for line in lines:
        pos = (int(8 * scale / 3), y)
        size = 0.55 * scale / 3
        cv2.putText(img, line, pos, FONT, size, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, line, pos, FONT, size, (255, 255, 255), 1, cv2.LINE_AA)
        y += int(26 * scale / 3)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="path to a saved .zip model")
    ap.add_argument("--random", action="store_true",
                    help="record a random agent instead of a model")
    ap.add_argument("--env", choices=GAMES, default="SpaceInvaders")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--out", default=None, help="output .mp4 path")
    ap.add_argument("--fps", type=int, default=60,
                    help="60 = real time (every game frame), 120 = double speed")
    ap.add_argument("--scale", type=float, default=3.0,
                    help="upscale factor (3 gives a 960x630 video)")
    ap.add_argument("--label", default=None, help="text shown on every frame")
    ap.add_argument("--no-overlay", action="store_true")
    ap.add_argument("--no-maxpool", action="store_true",
                    help="do not blend consecutive frames (bullets may vanish)")
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    if not args.model and not args.random:
        raise SystemExit("pass --model <path> or --random")

    name = "random" if args.random else os.path.basename(os.path.dirname(args.model))
    label = args.label or name
    out = args.out or os.path.join("videos", f"{name}.mp4")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    # reward="noclip" keeps the true game scores, so the overlay can show the
    # real running score. It has no effect on the agent, which never sees them.
    env = build_env(GAMES[args.env], n_envs=1, seed=args.seed, monitor_dir=None,
                    subproc=False, reward="noclip", life_loss_terminal=False)
    ale = env.get_attr("unwrapped")[0].ale

    model = None
    if not args.random:
        algo = DQN if "dqn" in args.model.lower() else PPO
        model = algo.load(args.model, device="auto",
                          custom_objects={"learning_rate": 0.0,
                                          "lr_schedule": lambda _: 0.0,
                                          "clip_range": lambda _: 0.0})

    h, w = ale.getScreenRGB().shape[:2]              # 210 x 160
    size = (int(w * 2 * args.scale), int(h * args.scale))   # 2x wide: pixel aspect
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, size)
    if not writer.isOpened():
        raise SystemExit(f"could not open {out} for writing")

    # Capture EVERY game frame, not one in four. The Atari 2600 drew bullets on
    # alternate frames, and the player's and the aliens' shots sit on opposite
    # phases; sampling only the last frame of each 4-frame block always lands on
    # the same phase, so one of them is never visible. Hooking the innermost
    # env records all four frames per decision without changing what the agent
    # sees or does.
    inner = env.get_attr("unwrapped")[0]
    captured = []
    inner_step = inner.step

    def step_and_capture(action):
        result = inner_step(action)
        captured.append(ale.getScreenRGB())
        return result

    inner.step = step_and_capture

    obs = env.reset()
    captured.clear()
    scores, score, frames = [], 0.0, 0
    prev_raw = None
    print(f"Recording {label} -> {out}")

    while len(scores) < args.episodes:
        if model is None:
            action = np.array([env.action_space.sample()])
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, rewards, _, infos = env.step(action)
        score += float(rewards[0])                   # true, unclipped score
        info = infos[0]

        for raw in captured:
            # a light blend with the previous frame imitates CRT persistence,
            # which is how these sprites were meant to be seen
            shown = raw if (args.no_maxpool or prev_raw is None) \
                else np.maximum(raw, prev_raw)
            prev_raw = raw

            wide = np.repeat(shown, 2, axis=1)
            frame = cv2.resize(wide, size, interpolation=cv2.INTER_NEAREST)
            if not args.no_overlay:
                draw_text(frame, [label,
                                  f"Game {len(scores) + 1}/{args.episodes}"
                                  f"   Score {int(score)}"
                                  f"   Lives {ale.lives()}"], args.scale)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            frames += 1
        captured.clear()

        if info.get("episode"):                      # a full game has ended
            scores.append(score)
            print(f"  game {len(scores)}: score = {score:.0f}")
            score = 0.0
            prev_raw = None
            captured.clear()

    writer.release()
    env.close()
    print(f"\nWrote {frames} frames "
          f"({frames / args.fps:.0f}s of video at {args.fps} fps)")
    print(f"Scores: {[int(s) for s in scores]}   mean {np.mean(scores):.0f}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
