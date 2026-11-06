"""
Reward-shaping wrappers for the reward-design ablation (COMP813 project).

The standard Atari setup clips every reward to its sign (+1 / 0 / -1), so
destroying a 200-point mothership and a 5-point alien look identical to the
agent. The ablation varies that signal in two ways:

  default       clip rewards to +1/0/-1 (the standard Atari setting)
  noclip        keep the true game scores, so high-value targets matter more
  lifepenalty   clipped rewards plus an explicit penalty for losing a life

Only the TRAINING environment is shaped. Evaluation always measures the real
game score, which is what makes the variants comparable.
"""
import numpy as np
from stable_baselines3.common.vec_env import VecEnvWrapper


class VecLifePenalty(VecEnvWrapper):
    """Subtract a fixed penalty from the reward whenever a life is lost.

    Applied outside the Atari reward clipping, so the penalty keeps its size:
    with clipping on, killing one alien is worth +1, so a penalty of 1.0 means
    "dying costs about as much as one kill".
    """

    def __init__(self, venv, penalty=1.0):
        super().__init__(venv)
        self.penalty = penalty
        self._lives = None

    def reset(self):
        self._lives = None
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        lives = np.array([info.get("lives", 0) for info in infos])
        if self._lives is not None:
            # max(..., 0) ignores the jump back up after a real game reset
            lost = np.maximum(self._lives - lives, 0)
            rewards = rewards - self.penalty * lost
        self._lives = lives
        return obs, rewards, dones, infos
