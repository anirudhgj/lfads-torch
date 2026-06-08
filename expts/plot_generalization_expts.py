"""
Cross-condition generalization R² heatmap for the LFADS model.

For each (true_cond, pred_cond) pair, the mean IC of `true_cond` training trials
is used to initialize the LFADS generator, while the controller input (CI) is taken
from the actual `pred_cond` trial data. R² is computed between the resulting
reconstruction and the actual neural data.

Diagonal = reconstruction using the correct condition's mean IC (in-distribution).
Off-diagonal = generalization to a different condition's dynamics.

Mirrors CLwithHN/baselines/expts/plot_generalization_expts.py for the LFADS model.
"""

import argparse
import sys
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.lfads_utils import (
    CONDITION_NAMES,
    DEVICE,
    LABELS,
    N_CONDITIONS,
    extract_ic_and_r2,
    load_model_and_dataloader,
    reconstruct_with_ic,
)

_dataset = __import__("os").environ.get("LFADS_DATASET", "syn")
SAVE_DIR = (
    Path(__file__).resolve().parents[1]
    / "plots"
    / "generalization_plots"
    / "train"
    / _dataset
)


def build_generalization_matrix(model, train_dl, ic_means, device):
    """
    Returns an (N_CONDITIONS, N_CONDITIONS) matrix where entry [r, c] is the
    mean per-trial R² when the mean IC of condition `r` is used to reconstruct
    condition `c` trials.
    """
    gen_matrix = np.zeros((N_CONDITIONS, N_CONDITIONS))
    raw_scores = np.zeros((N_CONDITIONS, N_CONDITIONS, sum(LABELS == 0)))

    # Compute mean IC per condition
    mean_ics = np.stack(
        [ic_means[LABELS == ci].mean(axis=0) for ci in range(N_CONDITIONS)]
    )  # (N_CONDITIONS, ic_dim)

    for true_ci in range(N_CONDITIONS):
        print(f"  Reconstructing with mean IC of '{CONDITION_NAMES[true_ci]}'...")
        preds, truth = reconstruct_with_ic(model, train_dl, mean_ics[true_ci], device)
        # preds/truth: (150, T, N)

        for pred_ci in range(N_CONDITIONS):
            idx = np.where(LABELS == pred_ci)[0]
            scores = [r2_score(truth[i].flatten(), preds[i].flatten()) for i in idx]
            gen_matrix[true_ci, pred_ci] = np.mean(scores)
            raw_scores[true_ci, pred_ci] = scores

    return gen_matrix, raw_scores


def main(args):
    device = args.device
    print("Loading model...")
    model, train_dl = load_model_and_dataloader(device=device)

    print("Extracting IC means...")
    ic_means, trial_r2, _, _ = extract_ic_and_r2(model, train_dl, device)

    print("Building generalization matrix...")
    gen_matrix, raw_scores = build_generalization_matrix(
        model, train_dl, ic_means, device
    )

    print("\nGeneralization R² matrix (rows=true IC, cols=pred data):")
    header = "         " + "  ".join(f"{n:8s}" for n in CONDITION_NAMES)
    print(header)
    for ri, rname in enumerate(CONDITION_NAMES):
        row = "  ".join(f"{gen_matrix[ri, ci]:8.4f}" for ci in range(N_CONDITIONS))
        print(f"{rname:8s}  {row}")
    print(f"\nDiagonal (in-distribution) mean R²: {np.diag(gen_matrix).mean():.4f}")
    print(
        f"Off-diagonal mean R²:               {gen_matrix[~np.eye(N_CONDITIONS, dtype=bool)].mean():.4f}"
    )

    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    # ── heatmap ───────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        gen_matrix,
        annot=True,
        fmt=".3f",
        annot_kws={"size": 13},
        xticklabels=CONDITION_NAMES,
        yticklabels=CONDITION_NAMES,
        cmap="viridis",
        vmin=gen_matrix.min() - 0.05,
        vmax=1.0,
        ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(
        "LFADS cross-condition generalization R²\n"
        "(row = mean IC used, col = condition reconstructed)",
        fontsize=13,
    )
    ax.set_xlabel("Reconstructed condition", fontsize=13)
    ax.set_ylabel("IC from condition", fontsize=13)
    ax.tick_params(axis="x", labelsize=12, rotation=30)
    ax.tick_params(axis="y", labelsize=12, rotation=0)
    fig.tight_layout()

    out = SAVE_DIR / "confusion_matrix_lfads_syn.svg"
    fig.savefig(out, format="svg", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"\nSaved: {out}")

    # ── diagonal vs off-diagonal box plot ────────────────────────────────────
    diag_scores = [raw_scores[ci, ci].tolist() for ci in range(N_CONDITIONS)]
    offdiag_scores = [
        raw_scores[ri, ci].tolist()
        for ri in range(N_CONDITIONS)
        for ci in range(N_CONDITIONS)
        if ri != ci
    ]

    fig2, ax2 = plt.subplots(figsize=(5, 5))
    bp = ax2.boxplot(
        [np.concatenate(diag_scores), np.concatenate(offdiag_scores)],
        labels=["In-condition\n(diagonal)", "Cross-condition\n(off-diagonal)"],
        patch_artist=True,
    )
    bp["boxes"][0].set_facecolor("#5eb3d4")
    bp["boxes"][1].set_facecolor("#d4865e")
    for box in bp["boxes"]:
        box.set_alpha(0.75)
    ax2.set_ylabel("R² (reconstruction)", fontsize=12)
    ax2.set_title("LFADS generalization: diagonal vs off-diagonal", fontsize=12)
    ax2.tick_params(labelsize=11)
    fig2.tight_layout()

    out2 = SAVE_DIR / "lfads_syn_generalization_boxplot.svg"
    fig2.savefig(out2, format="svg", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig2)
    print(f"Saved: {out2}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default=DEVICE)
    main(parser.parse_args())
