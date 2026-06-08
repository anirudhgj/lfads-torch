"""
Per-trial and per-condition reconstruction R² for the LFADS model.
Mirrors CLwithHN/baselines/expts/plot_training_r2_expts.py for the LFADS model.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.lfads_utils import (
    COLORS,
    CONDITION_NAMES,
    DEVICE,
    LABELS,
    N_CONDITIONS,
    extract_ic_and_r2,
    load_model_and_dataloader,
)

_dataset = __import__("os").environ.get("LFADS_DATASET", "syn")
SAVE_DIR = (
    Path(__file__).resolve().parents[1] / "plots" / "r2_bar_plot" / "train" / _dataset
)


def main(args):
    device = args.device
    print("Loading model...")
    model, train_dl = load_model_and_dataloader(device=device)

    print("Extracting IC means and R²...")
    ic_means, trial_r2, preds, truth = extract_ic_and_r2(model, train_dl, device)
    trial_r2 = np.array(trial_r2)

    overall_mean = np.mean(trial_r2)
    overall_std = np.std(trial_r2)
    print(f"  Overall R²: {overall_mean:.4f} ± {overall_std:.4f}")

    r2_by_cond = [trial_r2[LABELS == ci] for ci in range(N_CONDITIONS)]
    cond_means = [np.mean(v) for v in r2_by_cond]
    cond_sems = [np.std(v) / np.sqrt(len(v)) for v in r2_by_cond]
    for ci, name in enumerate(CONDITION_NAMES):
        print(f"  {name:8s}  R²: {cond_means[ci]:.4f} ± {cond_sems[ci]:.4f}")

    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    # ── overall single-bar plot ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(3, 5))
    ax.bar(
        [0],
        [overall_mean],
        yerr=[overall_std],
        capsize=5,
        color="#7a7c7d",
        edgecolor="black",
        width=0.5,
    )
    ax.set_xticks([0])
    ax.set_xticklabels(["LFADS"], fontsize=12)
    ax.set_ylabel("R² (reconstruction)", fontsize=12)
    ax.set_title("LFADS syn", fontsize=13)
    ax.set_ylim(max(0, overall_mean - 10 * overall_std), 1.002)
    fig.tight_layout()
    out = SAVE_DIR / "lfads_syn_r2_barplot.svg"
    fig.savefig(out, format="svg", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"Saved: {out}")

    # ── per-trial strip plot ───────────────────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    x = np.arange(len(trial_r2))
    scatter_colors = [COLORS[LABELS[i]] for i in range(len(trial_r2))]
    ax2.scatter(x, trial_r2, c=scatter_colors, s=25, alpha=0.75, edgecolors="none")
    ax2.axhline(
        overall_mean,
        color="black",
        linewidth=1.2,
        linestyle="--",
        label=f"mean={overall_mean:.4f}",
    )
    ax2.set_xlabel("Trial index", fontsize=12)
    ax2.set_ylabel("R² (reconstruction)", fontsize=12)
    ax2.set_title("LFADS per-trial reconstruction R²", fontsize=13)
    ax2.legend(fontsize=11)
    ax2.tick_params(labelsize=11)
    fig2.tight_layout()
    out2 = SAVE_DIR / "lfads_syn_r2_per_trial.svg"
    fig2.savefig(out2, format="svg", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig2)
    print(f"Saved: {out2}")

    # ── per-condition bar plot ─────────────────────────────────────────────────
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    x_pos = np.arange(N_CONDITIONS)
    ax3.bar(
        x_pos,
        cond_means,
        yerr=cond_sems,
        capsize=4,
        color=COLORS[:N_CONDITIONS],
        edgecolor="black",
        alpha=0.85,
    )
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(CONDITION_NAMES, rotation=30, ha="right", fontsize=12)
    ax3.set_ylabel("R² (reconstruction)", fontsize=12)
    ax3.set_title(
        f"LFADS reconstruction R² by condition\n"
        f"(overall {overall_mean:.4f} ± {overall_std:.4f})",
        fontsize=13,
    )
    ax3.set_ylim(max(0, min(cond_means) - 5 * max(cond_sems)), 1.002)
    fig3.tight_layout()
    out3 = SAVE_DIR / "lfads_syn_r2_by_condition.svg"
    fig3.savefig(out3, format="svg", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig3)
    print(f"Saved: {out3}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default=DEVICE)
    main(parser.parse_args())
