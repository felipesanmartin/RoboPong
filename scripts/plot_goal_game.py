#!/usr/bin/env python3
"""Figures for the single-arm air hockey goal task. Writes PNGs to figures/goal_game/.

1. training_curve.png  - goal rate during training, 0.50 m vs 0.80 m goal
   (EvalCallback logs: 15 one-shot episodes every 20k steps, averaged per 250k steps)
2. test_results.png    - goal rate on 200 test shots per model and goal width
3. wall_bounces.png    - goal rate split by side-wall bounces (300 shots, 0.50 m goal)
4. selfplay.png        - two-arm self-play: points won/lost vs the classical controller and
   vs the starting policy over training (saved_models/ur5e_selfplay/logs/benchmarks.json)

Usage (from RoboPong/): python3 scripts/plot_goal_game.py
"""

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "figures", "goal_game")

# Same look as the rebound-task figures: matplotlib defaults, boxed axes, framed legends
BLUE, GREEN, PURPLE, REF = "#1f77b4", "#2ca02c", "#9467bd", "#7f7f7f"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8.5})


def header(fig, title):
    """Centred figure title, as in the rebound-task figures."""
    fig.suptitle(title, fontsize=10.5)


def eval_goal_rate(run_dir, npz_sub=""):
    """(timesteps, goal rate per evaluation) from a run's EvalCallback logs."""
    logs = os.path.join(ROOT, "saved_models", run_dir, "logs")
    steps = np.load(os.path.join(logs, npz_sub, "evaluations.npz"))["timesteps"]
    with open(os.path.join(logs, "eval_monitor.csv")) as f:
        rows = list(csv.DictReader(f.readlines()[1:]))
    goals = np.array([float(r["goals"]) for r in rows]).reshape(len(steps), -1)
    return steps, goals.mean(axis=1)


def binned(steps, rate, width=250_000):
    """Mean goal rate per `width` steps (about 12 evaluations, 190 shots, per point)."""
    idx = np.ceil(steps / width).astype(int)  # (0, 250k] -> 1, (250k, 500k] -> 2, ...
    xs = [steps[idx == i].mean() for i in np.unique(idx)]
    ys = [rate[idx == i].mean() for i in np.unique(idx)]
    return np.array(xs), np.array(ys)


def training_curve():
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for run, label, color in [("ur5e_ppo_goal_arrival", "0.50 m goal", BLUE),
                              ("ur5e_ppo_goal_wide", "0.80 m goal", GREEN)]:
        x, y = binned(*eval_goal_rate(run))
        ax.plot(x / 1e6, y * 100, color=color, label=label)
    ax.axhline(24, color=REF, linestyle="--", linewidth=1, label="Rebound policy, 0.50 m goal (no goal training)")
    ax.set_ylim(0, 80)
    ax.set_xlim(left=-0.2)
    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel("Shots scored (%)")
    ax.set_title("Goal rate during training")
    ax.legend(loc="upper right")
    header(fig, "Single arm goal game: training progress by goal width")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "training_curve.png"), dpi=200)
    plt.close(fig)


def ci95(p, n):
    return 1.96 * np.sqrt(p * (1 - p) / n) * 100


def test_results():
    # Goal rate on 200 test shots (scripts/run_ur5e.py --env goal --episodes 200 --headless)
    models = ["Rebound policy\n(no goal training)", "Goal reward\n+ curriculum",
              "Goal reward\n+ arrival inputs", "Trained on\n0.80 m goal"]
    narrow = [24, 26, 30, None]
    wide = [36, 45, 42, 45]
    n = 200
    x = np.arange(len(models))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for vals, off, color, label in [(narrow, -w / 2, BLUE, "0.50 m goal"), (wide, w / 2, GREEN, "0.80 m goal")]:
        for xi, v in zip(x, vals):
            if v is None:
                ax.text(xi + off, 1, "not\ntested", ha="center", va="bottom", color=REF, fontsize=8)
                continue
            e = ci95(v / 100, n)
            ax.bar(xi + off, v, w, color=color, yerr=e, capsize=3, error_kw=dict(linewidth=1),
                   label=label if xi == 0 else None)
            ax.text(xi + off, v + e + 1, f"{v}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, models)
    ax.set_ylim(0, 60)
    ax.set_ylabel("Shots scored (%)")
    ax.set_title("Goal rate on 200 test shots (error bars: 95% interval; <=1% conceded)")
    ax.legend(loc="upper left")
    header(fig, "Single arm goal game: test results by goal width")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "test_results.png"), dpi=200)
    plt.close(fig)


def wall_bounces():
    # 300 shots, goal reward + arrival inputs (best), 0.50 m goal
    groups = [("Incoming puck", [("straight", 25.0, 216), ("off a side wall", 20.2, 84)]),
              ("Robot's shot", [("straight", 21.0, 100), ("banked off a side wall", 25.0, 200)])]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, (title, bars) in zip(axes, groups):
        for i, (label, v, n) in enumerate(bars):
            e = ci95(v / 100, n)
            ax.bar(i, v, 0.55, color=BLUE, yerr=e, capsize=3, error_kw=dict(linewidth=1))
            ax.text(i, v + e + 1, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks([0, 1], [f"{label}\n({n} shots)" for label, _, n in bars])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(title)
    axes[0].set_ylim(0, 40)
    axes[0].set_ylabel("Shots scored (%)")
    header(fig, "Single arm goal game: side-wall bounces (0.50 m goal, 300 shots, error bars: 95% interval)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "wall_bounces.png"), dpi=200)
    plt.close(fig)


def selfplay():
    path = os.path.join(ROOT, "saved_models", "ur5e_selfplay", "logs", "benchmarks.json")
    if not os.path.exists(path):
        print("no self-play benchmarks, skipping selfplay.png")
        return
    hist = json.load(open(path))
    steps = np.array([h["steps"] for h in hist]) / 1e6
    best = steps[int(np.argmax([h["score"] for h in hist]))]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
    for ax, key, title in [(axes[0], "blocker", "vs classical controller"),
                           (axes[1], "start", "vs policy before self-play")]:
        for field, color, label in [("win", BLUE, "Points won"), ("loss", PURPLE, "Points lost")]:
            y = np.array([h[key][field] for h in hist]) * 100
            ax.plot(steps, y, color=color, marker="o", markersize=3, label=label)
        ax.axvline(best, color=REF, linestyle="--", linewidth=1, label="Saved best model")
        ax.set_title(title)
        ax.set_xlabel("Training steps (millions)")
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Points (%)")
    axes[0].legend(loc="upper right")
    header(fig, "Two arm goal game: self-play progress (40 points per check; the rest are draws)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "selfplay.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    training_curve()
    test_results()
    wall_bounces()
    selfplay()
    print(f"Saved to {OUT}")
