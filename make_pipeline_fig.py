# -*- coding: utf-8 -*-
"""Figure 1 (Methods): observation pipeline, shared network, and the two heads.

Drawn on a 9.0 in canvas so that, placed at the 6.87 in text width, the labels
land at about 7 pt — close enough to the 9 pt captions to stay readable.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, ORANGE, GREY, LGREY, EDGE = "#1f77b4", "#ff7f0e", "#444444", "#f2f2f2", "#999999"
FS, FSS = 9.2, 8.0

W, H = 9.0, 2.07
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, 100); ax.set_ylim(0, 23)
ax.axis("off")


def box(x, y, w, h, lines, fc=LGREY, ec=EDGE, ls="solid"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0,rounding_size=0.5",
                                linewidth=0.8, facecolor=fc, edgecolor=ec,
                                linestyle=ls))
    step = 2.6
    y0 = y + h / 2 + (len(lines) - 1) * step / 2
    for i, t in enumerate(lines):
        ax.text(x + w / 2, y0 - i * step, t, ha="center", va="center",
                fontsize=FS if i == 0 else FSS,
                fontweight="bold" if i == 0 else "normal")


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=9, linewidth=1.0,
                                 color=GREY, shrinkA=0, shrinkB=0))


YB, HB = 11.0, 7.6
CY = YB + HB / 2                       # 14.8

box(0.5, YB, 15.0, HB, ["Atari frame", "210 × 160 RGB", "sticky p = 0.25"])
arrow(15.5, CY, 17.3, CY)
box(17.5, YB, 15.0, HB, ["Frame skip 4", "max over last 2", "recovers sprites"])
arrow(32.5, CY, 34.3, CY)
box(34.5, YB, 15.0, HB, ["84 × 84 grayscale", "stack 4 frames", "4 × 84 × 84"])
arrow(49.5, CY, 51.3, CY)
box(51.5, YB - 0.7, 21.0, HB + 1.4,
    ["Nature CNN", "conv 32@8×8/4 → 64@4×4/2",
     "conv 64@3×3/1 → FC 512"], fc="#eaf2f8", ec=BLUE)

xf = 74.6
arrow(72.5, CY, xf, CY)
ax.plot([xf, xf], [CY + 4.6, CY - 4.6], color=GREY, lw=1.0)
arrow(xf, CY + 4.6, 76.8, CY + 4.6)
arrow(xf, CY - 4.6, 76.8, CY - 4.6)

box(77.0, 16.4, 22.5, 6.0, ["PPO — method under study",
                            "policy π(a|s) + value V(s)"],
    fc="#fdf0e3", ec=ORANGE)
box(77.0, 7.2, 22.5, 6.0, ["DQN — algorithmic control",
                           "Q(s, a) + target network"])

box(0.5, 0.6, 72.0, 5.4,
    ["Training signal — evaluation always uses the true game score",
     "reward clipped to sign ±1  ·  life-loss termination on  ·  "
     "both varied in §4.3"],
    fc="white", ec=EDGE, ls=(0, (3, 2)))
box(74.0, 0.6, 25.5, 5.4,
    ["Reference ladder (§4.2)",
     "random · rule-based · human · DQN"],
    fc="white", ec=EDGE, ls=(0, (3, 2)))

fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
fig.savefig("/mnt/user-data/uploads/comp813_rl/results/method_pipeline.png",
            dpi=400, facecolor="white")
print("written")
