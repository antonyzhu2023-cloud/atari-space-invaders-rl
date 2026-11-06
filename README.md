# Deep RL on Atari Space Invaders — COMP813 Final Project

Yu (Antony) Zhu, AUT ID 25292872

PPO and DQN agents trained from raw pixels on `ALE/SpaceInvaders-v5`, compared
against a random policy, a hand-written rule-based policy and human play, then
analysed by how each game ended rather than by score alone. The same pipeline
is applied unchanged to `ALE/Riverraid-v5` as a transfer test.

Headline result: PPO at 10M steps scores **1126.7 ± 70.2** over three seeds
(50 evaluation games each), against 121.3 for random play and 476.7 for the
author. The agent nevertheless ends **90% of its games overrun by the aliens
with a life still in hand** — it learned to survive, not to clear the screen.

---

## 1. Setup — installation and dependencies

Tested on Windows 11 with Python 3.13.5 and an NVIDIA RTX 5060 Laptop GPU
(8 GB, CUDA 13.2). A CUDA GPU is strongly recommended: a 10M-step PPO run
takes 2h 45m on this machine and roughly ten times longer on CPU.

```bat
python -m venv .venv
.venv\Scripts\activate

:: GPU build of PyTorch. The reported results used torch 2.14.0+cu132 /
:: torchvision 0.29.0+cu132, which is what requirements.txt pins, so install
:: them from the matching index BEFORE requirements.txt. For a different card,
:: pick the CUDA build at https://pytorch.org/get-started/locally/ and relax
:: the two torch pins in requirements.txt to match.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132

pip install -r requirements.txt
```

Verify the installation, the two games and GPU training in one step
(~3 minutes):

```bat
python smoke_test.py
```

It should report `CUDA available: True`, play one random episode of each game,
and finish a short PPO run showing the achieved steps per second.

No dataset download is needed: the Atari ROMs ship with `ale-py`, so after the
install above the code runs offline.

---

## Pretrained models (optional)

Model files are too large to keep in the git history, so the three best
models are attached to the **Releases** page of this repository. To watch an
agent play without retraining, download the files and place each one at the
path shown:

| Release file | Save as | Description |
|---|---|---|
| `ppo_spaceinvaders_10M_seed0.zip` | `models/SpaceInvaders_ppo_s0_10M/best_model.zip` | Main PPO agent, 10M steps |
| `dqn_spaceinvaders_3M_seed0.zip` | `models/SpaceInvaders_dqn_s0_3M/best_model.zip` | DQN control, 3M steps |
| `ppo_riverraid_10M_seed0.zip` | `models/Riverraid_ppo_s0_10M/best_model.zip` | PPO transfer to River Raid, 10M steps |

```bat
python play.py --model models\SpaceInvaders_ppo_s0_10M\best_model.zip --env SpaceInvaders
python play.py --model models\Riverraid_ppo_s0_10M\best_model.zip --env Riverraid
```

---

## 2. Files

| File | Purpose |
|---|---|
| `train.py` | Train PPO or DQN. All experiments are launched from here. |
| `baselines.py` | Random and rule-based agents, evaluated over many games. |
| `evaluate.py` | Final 50-game evaluation plus the failure-mode analysis. |
| `human_play.py` | Play the game yourself under the agents' conditions. |
| `play.py` | Watch a trained model in a live window. |
| `record.py` | Render a trained model to an MP4. |
| `reward_wrappers.py` | The life-penalty wrapper used in the reward ablation. |
| `summarize_eval.py` | Learning-curve figure + per-run evaluation CSVs. |
| `plot_deaths.py` | Death-position and game-ending figure. |
| `summarize_all.py` | Collects every reported number into one Markdown file. |
| `count_experience.py` | Counts training steps, frames and episodes from the run logs. |
| `smoke_test.py` | Environment and GPU check. |

The scripts that take options — `train.py`, `baselines.py`, `evaluate.py`, `play.py`,
`record.py`, `human_play.py`, `summarize_eval.py`, `plot_deaths.py` — document them
with `--help`. `smoke_test.py`, `summarize_all.py` and `count_experience.py` take no
arguments, and `reward_wrappers.py` is a module imported by `train.py`, not a script.

`results/` is included in this archive: the evaluation CSVs and the two
report figures, so every number and figure in the report can be checked
without retraining.

Directories created at run time and not included here: `models/` checkpoints,
`logs/` TensorBoard and monitor files, `videos/` MP4s, `data/` ROM cache. Two
scripts read `logs/` rather than `results/` and therefore need the training
runs to exist before they will work: `summarize_eval.py` (learning curves) and
`count_experience.py` (step counts). `plot_deaths.py` and `summarize_all.py`
work from the shipped CSVs alone.

---

## 3. Reproducing the reported results

Total training time is about **21 GPU-hours**. The commands below are in the
order the results appear in the report.

### 3.1 Baselines (~2 minutes)

```bat
python baselines.py --episodes 30
```

Writes `results/baselines.csv`. Expected: random 121.3 ± 56.5,
rule-based 238.0 ± 175.9 on Space Invaders, random 1522.3 ± 269.2 on
River Raid. These are deterministic given the fixed seeds and reproduce
exactly.

### 3.2 Main result — PPO, 10M steps, 3 seeds (2h 45m each)

```bat
python train.py --env SpaceInvaders --algo ppo --steps 10000000 --seed 0 --tag 10M
python train.py --env SpaceInvaders --algo ppo --steps 10000000 --seed 1 --tag 10M
python train.py --env SpaceInvaders --algo ppo --steps 10000000 --seed 2 --tag 10M
```

### 3.3 Matched-budget comparison — PPO vs DQN at 3M steps

```bat
python train.py --env SpaceInvaders --algo ppo --steps 3000000 --seed 0 --tag 3M   ::  53 min
python train.py --env SpaceInvaders --algo ppo --steps 3000000 --seed 1 --tag 3M
python train.py --env SpaceInvaders --algo dqn --steps 3000000 --seed 0 --tag 3M   :: ~3 hours
python train.py --env SpaceInvaders --algo dqn --steps 3000000 --seed 1 --tag 3M
```

The PPO 3M runs are trained separately rather than taken as a prefix of the
10M runs: the learning rate and clip range decay linearly to the **end of the
scheduled run**, so a 3M run is not the first three million steps of a 10M
one.

DQN needs roughly 3 GB for its replay buffer. Close other applications first;
on a 16 GB machine this was the binding constraint and is why the buffer was
not enlarged.

### 3.4 Reward-design ablation (~45 min each)

```bat
python train.py --env SpaceInvaders --algo ppo --steps 3000000 --seed 0 --reward noclip   --tag 3M_noclip
python train.py --env SpaceInvaders --algo ppo --steps 3000000 --seed 0 --reward lifepenalty --tag 3M_lifepen
```

`noclip` removes the sign-clipping of rewards; `lifepenalty` keeps clipping and
subtracts 1.0 for each lost life. Only the training signal changes —
evaluation always uses the true game score, which is what makes the variants
comparable.

### 3.5 Transfer to River Raid (3 hours)

```bat
python train.py --env Riverraid --algo ppo --steps 10000000 --seed 0 --tag 10M
```

### 3.6 Final evaluation and figures (~50 minutes)

```bat
python evaluate.py --episodes 50 ^
  --models models\SpaceInvaders_ppo_s0_10M\best_model.zip ^
           models\SpaceInvaders_ppo_s1_10M\best_model.zip ^
           models\SpaceInvaders_ppo_s2_10M\best_model.zip ^
           models\SpaceInvaders_ppo_s0_3M\best_model.zip ^
           models\SpaceInvaders_dqn_s0_3M\best_model.zip ^
           models\SpaceInvaders_ppo_s0_3M_noclip\best_model.zip ^
  --labels PPO-10M-s0 PPO-10M-s1 PPO-10M-s2 PPO-3M DQN-3M PPO-3M-noclip

python summarize_eval.py --exclude SpaceInvaders_ppo_s0 ^
  --label SpaceInvaders_ppo_10M="PPO (10M budget)" ^
          SpaceInvaders_ppo_3M="PPO (3M budget)" ^
          SpaceInvaders_dqn_3M="DQN (3M budget)"

python plot_deaths.py
python summarize_all.py
python count_experience.py
```

Outputs: `results/final_eval.csv`, `results/final_deaths.csv`,
`results/eval_curves.png` (Figure 1), `results/death_analysis.png`
(Figure 2), `results/report_numbers.md` (every number quoted in the report),
`results/experience.md` (Table 10 in Appendix B).

### 3.7 Human reference

```bat
python human_play.py --games 5
```

Arrow keys or A/D to move, space to fire, arrow+space to move while firing.
Scores append to `results/human_baseline.csv`. The default renderer shows
every game frame; `--no-maxpool` disables the frame blending used to imitate
CRT persistence.

### 3.8 Demonstration videos

```bat
python record.py --model models\SpaceInvaders_ppo_s2_10M\best_model.zip --episodes 3 --label "PPO 10M steps"
python record.py --random --episodes 2 --label "Random baseline"
```

MP4s land in `videos/`. Frames are written directly to the file, so the result
does not depend on the display refresh rate.

---

## 4. Implementation notes

**Observation pipeline.** The standard Atari preprocessing from Mnih et al.
(2015) via Stable-Baselines3's `AtariWrapper`: up to 30 no-op resets, frame
skip 4 with a pixel-wise maximum over the last two frames, 84x84 grayscale,
4-frame stack, rewards clipped to their sign. The v5 environments keep sticky
actions (p = 0.25) as recommended by Machado et al. (2018). The agent acts 15
times per second of game time.

**`VecTransposeImage` is applied explicitly** in `build_env` rather than being
added implicitly by the library, so that the training and evaluation
environments are wrapped identically. Note that this ordering affects
training: see the regression note below.

**Life-loss termination is on for training and off for evaluation.** During
training, ending an episode at each lost life truncates value bootstrapping at
death. During evaluation it would cause the vectorised environment to
auto-reset mid-game, making individual deaths unobservable — so it is disabled
there. Scores are unaffected, because the monitor that records them sits below
all wrappers.

**Death classification** (`evaluate.py`) reads the frame the agent acted on
immediately before losing a life. Rows of aliens are detected by counting
pixels of the alien colour per screen row, with a threshold of 6 to
distinguish a block from a one- or two-pixel bullet; if the lowest such row is
within 35 pixels of the cannon the death is attributed to the aliens having
descended, otherwise to enemy fire. Game endings are classified separately,
since Space Invaders also ends the moment the alien block lands — an ending
with more than one life remaining is unambiguous.

**Colour constants** (`baselines.py`) were measured from the frames rather
than looked up: the cannon is (50, 132, 50); aliens and their bullets share
(134, 134, 29); the player's own shots are (142, 142, 142). The rule-based
agent uses the last of these to tell an incoming threat from its own fire.

---

## 5. Reproducibility

Three fixed-seed 100k-step runs produced identical results on this machine
(evaluation score 270.00 ± 0.00, episode length 2151.00 in all three), so the
pipeline is exactly reproducible here.

**Regression note.** Midway through the experiments, `train.py` was refactored
to specify the image-transpose wrapper explicitly. This was expected to be a
no-op; a regression test showed it was not, moving the 100k-step evaluation
score reproducibly from 285.00 to 270.00, because the wrapper order relative
to frame stacking changes the channel layout the network receives. All
within-comparison runs share one code version: the three PPO-10M seeds predate
the change, and every 3M run plus both reward ablations follow it. No reported
comparison crosses that boundary.

---

## 6. Attribution

Algorithms, network architecture and hyperparameters are from the published
sources cited in the report (Mnih et al. 2015; Schulman et al. 2017;
Stable-Baselines3; RL Baselines3 Zoo) and were not reimplemented. The
environment is the Arcade Learning Environment via Gymnasium. Original work in
this project is the experimental design, the rule-based baseline, the
reward-shaping wrapper, the human-play interface, the failure-mode analysis
and all reporting.

Generative AI was used as a coding and drafting assistant. All experiments were
executed, verified and interpreted by the author.
