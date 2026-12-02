"""Controller comparison bars and training curves (seed-42 models), matplotlib defaults."""
import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "figures")

# Each reward keeps one colour in every figure
REWARD_COLOR = {"rebound": "tab:blue", "sparse": "tab:purple", "dense": "tab:green"}
CLASSICAL = "tab:gray"


def wilson(k, n, z=1.96):
    """95% Wilson interval for k successes out of n, as (lower, upper) error lengths."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(p - (c - h), 0.0), max((c + h) - p, 0.0)


def best(results, prefix):
    """Highest survival rate, ties broken by hits."""
    cands = {k[len(prefix):]: v for k, v in results.items() if k.startswith(prefix)}
    name = max(cands, key=lambda r: (cands[r]["survival_rate"], cands[r]["hits_mean"]))
    return name, cands[name]


def bar_figure(entries, title, path):
    """entries: list of (label, color, result dict)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    metrics = [("Interception rate (%)", "interception"), ("Puck kept in play (% of episodes)", "survival"),
               ("Hits per episode", "hits")]
    x = np.arange(len(entries))
    for ax, (name, key) in zip(axes, metrics):
        vals, errs = [], []
        for _, _, r in entries:
            if key == "interception":
                vals.append(100 * r["interception_rate"]); errs.append([100 * e for e in wilson(r["intercepted"], r["trials"])])
            elif key == "survival":
                vals.append(100 * r["survival_rate"]); errs.append([100 * e for e in wilson(r["survived"], r["episodes"])])
            else:
                vals.append(r["hits_mean"]); errs.append([1.96 * r["hits_se"]] * 2)
        ax.bar(x, vals, color=[c for _, c, _ in entries], yerr=np.array(errs).T, capsize=4)
        for xi, v, e in zip(x, vals, errs):
            label = f"{v:.1f}%" if key == "interception" else f"{v:.0f}%" if key == "survival" else f"{v:.1f}"
            ax.annotate(label, (xi, v + e[1]), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom")
        if key != "hits":
            ax.set_ylim(0, 110)
        else:
            ax.set_ylim(0, max(v + e[1] for v, e in zip(vals, errs)) * 1.15)
        ax.set_xticks(x, [l for l, _, _ in entries])
        ax.set_title(name)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


MAX_STEPS = 10_027_008  # every run's first 10M training steps


def load_curve(files):
    """Concatenate monitor CSVs into (cumulative env steps, episode length, hits), up to MAX_STEPS."""
    steps, lengths, hits = [], [], []
    total = 0
    for f in files:
        for row in csv.DictReader(l for l in open(f) if not l.startswith("#")):
            total += int(row["l"])
            if total > MAX_STEPS:
                break
            steps.append(total); lengths.append(int(row["l"])); hits.append(float(row["rebounds"]))
    return np.array(steps), np.array(lengths), np.array(hits)


def binned(steps, values, width=500_000):
    edges = np.arange(0, steps.max() + width, width)
    idx = np.digitize(steps, edges)
    centers, means = [], []
    for b in range(1, len(edges)):
        m = idx == b
        # Skip the partial bin at the end, which only holds the few episodes finished just before training stopped
        if m.sum() >= 5 and edges[b] <= steps.max():
            # Plot at the bin's mean step, so curves end where training actually ended
            centers.append(steps[m].mean()); means.append(values[m].mean())
    return np.array(centers) / 1e6, np.array(means)


def curve_figure(groups, title, path, classical_hits=None, legend_below=False):
    """groups: list of (label suffix, curves, max episode length, linestyle)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    panels = [("Puck kept in play (% of episode length)", "len"), ("Hits per episode", "hits")]
    for ax, (name, key) in zip(axes, panels):
        for suffix, curves, max_len, style in groups:
            for reward, (steps, lengths, hits) in curves.items():
                vals = 100 * lengths / max_len if key == "len" else hits
                ax.plot(*binned(steps, vals), color=REWARD_COLOR[reward], linestyle=style,
                        label=f"{reward.capitalize()} reward{suffix}")
        if key == "hits" and classical_hits is not None:
            ax.axhline(classical_hits, color=CLASSICAL, linestyle="--", label="Classical controller")
        if key == "len":
            ax.set_ylim(0, 100)
        ax.set_xlabel("Training steps (millions)")
        ax.set_title(name)
        if not legend_below:
            ax.legend(loc="lower right")
    fig.suptitle(title)
    if legend_below:
        # Six series overlap the data in either panel, so one legend sits under both
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3)
        fig.tight_layout(rect=(0, 0.13, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    single = json.load(open(f"{OUT}/data/eval_single.json"))
    two = {}
    for w in ["two_arm_classical", "two_arm_independent", "two_arm_shared"]:
        two.update(json.load(open(f"{OUT}/data/eval_{w}.json")))

    r1, s1 = best(single, "ppo_")
    bar_figure(
        [("Classical\ncontroller", CLASSICAL, single["classical"]), (f"PPO\n({r1} reward)", REWARD_COLOR[r1], s1)],
        "Single arm: PPO vs. classical controller",
        f"{OUT}/plots/single_arm_comparison.png",
    )
    bar_figure(
        [("Classical\ncontroller", CLASSICAL, two["classical"]),
         ("PPO, individual rewards\n(sparse reward)", REWARD_COLOR["sparse"], two["independent_sparse"])],
        "Collaborative two-arm game: PPO vs. classical controller",
        f"{OUT}/plots/two_arm_comparison.png",
    )

    m = f"{ROOT}/saved_models"
    single_curves = {r: load_curve([f"{m}/reward_comparison_10M_stable/{r}/logs/train_monitor.csv"]) for r in REWARD_COLOR}
    shared_curves = {
        r: load_curve([f"{m}/ur5e_ppo_two_arm_{r}/logs/train_monitor.csv"]) for r in REWARD_COLOR
    }
    curve_figure(
        [("", single_curves, 500, "-")],
        "Single arm: training progress by reward function",
        f"{OUT}/plots/single_arm_training.png",
        classical_hits=single["classical"]["hits_mean"],
    )
    # Individual-reward policies are trained alone in the single-arm env, so their curves come from there
    curve_figure(
        [(", individual", single_curves, 500, "-"), (", shared", shared_curves, 1000, "--")],
        "Collaborative two-arm game: training progress by reward function",
        f"{OUT}/plots/two_arm_training.png",
        legend_below=True,
    )
    print("best single:", r1)
