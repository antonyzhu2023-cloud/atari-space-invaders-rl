"""
Summarise evaluation results from training runs (COMP813 final project).

Runs that differ only in their seed (e.g. SpaceInvaders_ppo_s0_10M,
SpaceInvaders_ppo_s1_10M) are grouped automatically. For each group the plot
shows the mean across seeds as a line and +/- one standard deviation across
seeds as a shaded band - the usual way RL results are reported.

Outputs:
  results/eval_<run>.csv      one row per evaluation point, per run
  results/eval_curves.png     report-ready figure

Usage:
    python summarize_eval.py
    python summarize_eval.py --exclude SpaceInvaders_ppo_s0      # drop a test run
    python summarize_eval.py --label SpaceInvaders_ppo_10M=PPO   # nicer legend
"""
import argparse
import csv
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")                       # save to file, no window needed
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

BASELINES = {"random": 121.3, "rule-based": 238.0}   # from results/baselines.csv
SEED_RE = re.compile(r"_s(\d+)")


def load(run_dir):
    d = np.load(os.path.join(run_dir, "evaluations.npz"))
    scores = d["results"]                   # shape: (n_evals, n_episodes)
    lengths = d["ep_lengths"]               # in raw game frames
    return d["timesteps"], scores.mean(axis=1), scores.std(axis=1), lengths.mean(axis=1)


def smooth(y, k):
    """Trailing moving average that keeps the original length."""
    if k <= 1:
        return y
    c = np.cumsum(np.insert(y, 0, 0.0))
    out = np.empty_like(y, dtype=float)
    for i in range(len(y)):
        lo = max(0, i - k + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", nargs="*", default=[], help="run names to skip")
    ap.add_argument("--label", nargs="*", default=[],
                    help="group=Legend pairs, e.g. SpaceInvaders_ppo_10M=PPO")
    ap.add_argument("--smooth", type=int, default=5,
                    help="moving-average window (evaluation points)")
    ap.add_argument("--no-baselines", action="store_true")
    args = ap.parse_args()
    labels = dict(p.split("=", 1) for p in args.label)

    run_dirs = sorted(os.path.dirname(p) for p in
                      glob.glob(os.path.join("logs", "*", "evaluations.npz")))
    run_dirs = [d for d in run_dirs if os.path.basename(d) not in args.exclude]
    if not run_dirs:
        print("No evaluations.npz found under logs/")
        return
    os.makedirs("results", exist_ok=True)

    # ---- per-run CSVs + group runs by name with the seed removed ----------
    groups = {}
    for rd in run_dirs:
        run = os.path.basename(rd)
        steps, mean, std, length = load(rd)
        with open(os.path.join("results", f"eval_{run}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timesteps", "mean_score", "std_score", "mean_length_frames"])
            w.writerows(zip(steps.tolist(), mean.round(2), std.round(2),
                            length.round(1)))
        groups.setdefault(SEED_RE.sub("", run), []).append((run, steps, mean, length))

    # ---- plot -------------------------------------------------------------
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    print(f"{'group':<28}{'seeds':>6}{'best':>9}{'final 1M avg':>15}{'final length':>14}")
    print("-" * 72)
    for i, (g, runs) in enumerate(sorted(groups.items())):
        c = colors[i % len(colors)]
        n = min(len(r[1]) for r in runs)            # align on shortest run
        steps = runs[0][1][:n]
        curves = np.stack([smooth(r[2][:n], args.smooth) for r in runs])
        m = curves.mean(axis=0)
        name = labels.get(g, g)
        if len(runs) > 1:
            s = curves.std(axis=0)
            ax.fill_between(steps, m - s, m + s, color=c, alpha=0.2, linewidth=0)
            ax.plot(steps, m, color=c, label=f"{name} (mean of {len(runs)} seeds)")
        else:
            ax.plot(steps, runs[0][2][:n], color=c, alpha=0.25, linewidth=1)
            ax.plot(steps, m, color=c, label=f"{name} (1 seed)")
        raw = np.stack([r[2][:n] for r in runs]).mean(axis=0)
        lens = np.stack([r[3][:n] for r in runs]).mean(axis=0)
        tail = steps > steps[-1] - 1_000_000
        print(f"{g:<28}{len(runs):>6}{raw.max():>9.1f}"
              f"{raw[tail].mean():>15.1f}{lens[tail].mean():>14.0f}")

    if not args.no_baselines:
        for (name, val), ls in zip(BASELINES.items(), ["--", ":"]):
            ax.axhline(val, ls=ls, c="grey", linewidth=1.2, label=f"{name} ({val})")

    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1e6:g}M"))
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Evaluation score")
    ax.legend(fontsize=9, loc="upper left", frameon=False)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join("results", "eval_curves.png")
    fig.savefig(out, dpi=200)
    print(f"\nScores smoothed with a {args.smooth}-point moving average.")
    print(f"Saved plot to {out}")


if __name__ == "__main__":
    main()
