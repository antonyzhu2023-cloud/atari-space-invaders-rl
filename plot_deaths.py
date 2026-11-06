"""
Figure: where agents die, and how their games end (COMP813 final project).

Reads results/final_deaths.csv and results/final_eval.csv and writes
results/death_analysis.png - two panels:

  left   distribution of the cannon's horizontal position at the moment of
         death, which exposes the left-wall bias of the PPO agents and the
         corner collapse of the no-clipping ablation
  right  how each model's games ended: overrun by the aliens, or out of lives

Usage:
    python plot_deaths.py
    python plot_deaths.py --pool "PPO-10M*=PPO 10M (3 seeds)"
"""
import argparse
import csv
import fnmatch
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# play area in screen columns, measured from the frames
X_MIN, X_MAX = 20, 140
DEFAULT_POOL = ["PPO-10M*=PPO 10M (3 seeds)",
                "DQN-3M=DQN 3M",
                "PPO-3M-noclip=No reward clipping"]


def read_csv(path):
    if not os.path.exists(path):
        raise SystemExit(f"missing {path} - run evaluate.py first")
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def group_of(name, pool):
    for pattern, label in pool:
        if fnmatch.fnmatch(name, pattern):
            return label
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", nargs="*", default=DEFAULT_POOL,
                    help="pattern=label pairs deciding which models to plot")
    ap.add_argument("--out", default=os.path.join("results", "death_analysis.png"))
    args = ap.parse_args()
    pool = [p.split("=", 1) for p in args.pool]

    deaths = read_csv(os.path.join("results", "final_deaths.csv"))
    games = read_csv(os.path.join("results", "final_eval.csv"))

    plt.rcParams.update({"font.size": 10})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # ---- left panel: where deaths happen -----------------------------
    bins = np.arange(X_MIN, X_MAX + 1, 10)
    order = [label for _, label in pool]
    for i, label in enumerate(order):
        xs = [float(r["player_x"]) for r in deaths
              if r["player_x"] and group_of(r["model"], pool) == label]
        if not xs:
            continue
        frac, _ = np.histogram(xs, bins=bins)
        frac = frac / max(frac.sum(), 1) * 100
        ax1.step(bins[:-1], frac, where="post", color=colors[i % len(colors)],
                 label=f"{label}  (n={len(xs)})", linewidth=1.8)
        ax1.fill_between(bins[:-1], frac, step="post",
                         color=colors[i % len(colors)], alpha=0.15)

    ax1.set_xlabel("cannon position at death (screen column)")
    ax1.set_ylabel("% of that model's deaths")
    ax1.set_title("Where the agents die")
    ax1.axvspan(X_MIN, 50, color="grey", alpha=0.10, linewidth=0)
    ax1.axvspan(110, X_MAX, color="grey", alpha=0.10, linewidth=0)
    top = ax1.get_ylim()[1] * 1.35          # headroom for the legend
    ax1.set_ylim(0, top)
    ax1.text(35, top * 0.03, "left wall", ha="center", fontsize=8,
             color="dimgrey")
    ax1.text(125, top * 0.03, "right wall", ha="center", fontsize=8,
             color="dimgrey")
    ax1.legend(fontsize=8, frameon=False, loc="upper center")
    ax1.grid(alpha=0.3)
    ax1.spines[["top", "right"]].set_visible(False)

    # ---- right panel: how games end -----------------------------------
    models, seen = [], set()
    for r in games:
        if r["model"] not in seen:
            models.append(r["model"])
            seen.add(r["model"])
    inv, out = [], []
    for m in models:
        sel = [r for r in games if r["model"] == m]
        n = len(sel)
        k = sum(r["end_cause"] == "aliens_reached_bottom" for r in sel)
        inv.append(100 * k / n)
        out.append(100 * (n - k) / n)

    y = np.arange(len(models))
    ax2.barh(y, inv, color="#2a6f97", label="aliens reached the bottom")
    ax2.barh(y, out, left=inv, color="#c4552b", label="ran out of lives")
    for i, v in enumerate(inv):
        ax2.text(v - 3, i, f"{v:.0f}%", va="center", ha="right", fontsize=8,
                 color="white")
    ax2.set_yticks(y)
    ax2.set_yticklabels(models, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("% of games (50 per model)")
    ax2.set_title("How the games ended")
    ax2.set_xlim(0, 100)
    ax2.legend(fontsize=8, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"Saved {args.out}")

    # numbers for the caption
    print("\nleft-wall vs right-wall share of deaths:")
    for _, label in pool:
        xs = np.array([float(r["player_x"]) for r in deaths
                       if r["player_x"] and group_of(r["model"], pool) == label])
        if xs.size:
            print(f"  {label:<26} left {np.mean(xs < 50):.0%}  "
                  f"centre {np.mean((xs >= 50) & (xs <= 110)):.0%}  "
                  f"right {np.mean(xs > 110):.0%}  (n={xs.size})")


if __name__ == "__main__":
    main()
