"""Compare the trained models with the base model and draw the figures.

Example: python -m scripts.analyze
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

from src.passk import K_VALUES, bootstrap_ci, compare_models, pass_at_k_table

SEEDS = [42, 43]
ANSWERS = 256  # 128 answers from each seed
OUTPUT = "results/figures"

# the figures are for the poster, so their labels are in Croatian
DATASETS = {"gsm8k": "GSM8K", "math": "MATH"}
REWARDS = {"accuracy": "točnost", "format": "točnost + format", "random": "nasumična"}
COLORS = {"base": "#666666", "accuracy": "#257de0", "format": "#f47230", "random": "#00b894"}

plt.rcParams.update({
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e5e5e5",
    "axes.axisbelow": True,
})


def load_results(dataset, model):
    """Add up the correct answers from both seeds. Returns None if a result is missing."""
    total = None
    for seed in SEEDS:
        path = f"results/{dataset}_{model}_seed{seed}/per_problem.csv"
        if not os.path.exists(path):
            return None
        df = pd.read_csv(path)
        if total is None:
            total = df[["id", "level", "correct"]].copy()
        else:
            assert list(total["id"]) == list(df["id"])
            total["correct"] += df["correct"]
    return total


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUTPUT}/{name}.pdf")
    fig.savefig(f"{OUTPUT}/{name}.png", dpi=200)
    plt.close(fig)


def set_k_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(K_VALUES)
    ax.set_xticklabels(K_VALUES)
    ax.minorticks_off()
    ax.set_xlabel("k (broj pokušaja)")


def make_table(tables):
    rows = []
    for dataset in DATASETS:
        base = tables[dataset, "base"]
        for reward in REWARDS:
            if (dataset, reward) not in tables:
                continue
            model = tables[dataset, reward]
            difference, low, high = compare_models(base, model)
            for i, k in enumerate(K_VALUES):
                rows.append({
                    "dataset": dataset,
                    "reward": reward,
                    "k": k,
                    "base": 100 * base[:, i].mean(),
                    "model": 100 * model[:, i].mean(),
                    "difference": 100 * difference[i],
                    "ci_low": 100 * low[i],
                    "ci_high": 100 * high[i],
                })
    return pd.DataFrame(rows).round(1)


def plot_curves(tables):
    """pass@k curves of the base model and the model trained with the accuracy reward."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        for model, label in [("base", "bazni model"), ("accuracy", "GRPO (točnost)")]:
            table = tables[dataset, model]
            mean = 100 * table.mean(axis=0)
            low, high = bootstrap_ci(table)
            ax.fill_between(K_VALUES, 100 * low, 100 * high, color=COLORS[model], alpha=0.1, lw=0)
            ax.plot(K_VALUES, mean, color=COLORS[model], lw=2, marker="o", ms=7,
                    markeredgecolor="white", label=label)
            # the trained model is above the base model at k = 1
            offset = 12 if model == "accuracy" else -20
            ax.annotate(f"{mean[0]:.1f} %".replace(".", ","), (1, mean[0]), xytext=(0, offset),
                        textcoords="offset points", ha="center", color="#191919")
        ax.set_title(DATASETS[dataset])
        ax.set_ylim(0, 100)
        ax.set_xlim(0.5, 160)
        set_k_axis(ax)
    axes[0].set_ylabel("pass@k (%)")
    axes[0].legend(loc="lower right", frameon=False)
    save_figure(fig, "pass_at_k")


def plot_differences(comparison):
    """How much each reward changes pass@k compared with the base model."""
    rewards = [r for r in REWARDS if r in set(comparison["reward"])]
    fig, axes = plt.subplots(len(DATASETS), len(rewards), sharex=True, sharey=True, squeeze=False,
                             figsize=(3.6 * len(rewards) + 0.6, 6))
    for row, dataset in enumerate(DATASETS):
        for column, reward in enumerate(rewards):
            ax = axes[row, column]
            part = comparison[(comparison["dataset"] == dataset) & (comparison["reward"] == reward)]
            ax.axhline(0, color="#666666", lw=1.5, ls=(0, (6, 4)))
            ax.fill_between(part["k"], part["ci_low"], part["ci_high"], color=COLORS[reward], alpha=0.15, lw=0)
            ax.plot(part["k"], part["difference"], color=COLORS[reward], lw=2, marker="o", ms=7,
                    markeredgecolor="white")
            ax.set_title(f"{DATASETS[dataset]}, {REWARDS[reward]}", fontsize=12)
            set_k_axis(ax)
            if row == 0:
                ax.set_xlabel("")
        axes[row, 0].set_ylabel("razlika od baznog\n(postotni bodovi)")
    save_figure(fig, "difference_from_base")


def plot_math_levels(results):
    """MATH results for each difficulty level."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    base = results["math", "base"]
    trained = results["math", "accuracy"]
    for ax, k in zip(axes, [1, 128]):
        for model, df, shift, label in [("base", base, -0.17, "bazni model"),
                                        ("accuracy", trained, 0.17, "GRPO (točnost)")]:
            heights = []
            for level in range(1, 6):
                table = pass_at_k_table(df["correct"][df["level"] == level], ANSWERS)
                heights.append(100 * table[:, K_VALUES.index(k)].mean())
            positions = [level + shift for level in range(1, 6)]
            bars = ax.bar(positions, heights, width=0.3, color=COLORS[model], label=label)
            ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=10, color="#191919")
        ax.set_title(f"pass@{k}")
        ax.set_xlabel("razina težine")
        ax.set_ylim(0, 110)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(visible=False)
    axes[0].set_ylabel("riješeno (%)")
    axes[0].legend(loc="upper right", frameon=False)
    save_figure(fig, "math_levels")


def main():
    os.makedirs(OUTPUT, exist_ok=True)

    results = {}
    tables = {}
    for dataset in DATASETS:
        for model in ["base"] + list(REWARDS):
            df = load_results(dataset, model)
            if df is None:
                print(f"Missing results: {dataset}, {model}")
                continue
            results[dataset, model] = df
            tables[dataset, model] = pass_at_k_table(df["correct"], ANSWERS)

    comparison = make_table(tables)
    comparison.to_csv("results/comparison.csv", index=False)
    print(comparison[comparison["k"].isin([1, 8, 32, 128])].to_string(index=False))

    plot_curves(tables)
    plot_differences(comparison)
    plot_math_levels(results)


if __name__ == "__main__":
    main()
