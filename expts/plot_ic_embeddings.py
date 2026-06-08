"""
Produce three plots for LFADS IC embeddings:
  1. PCA of IC means colored by condition
  2. Confusion matrix from logistic regression on IC means
  3. Per-trial R² bar plot (per condition + overall)
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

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
SAVE_DIR = PROJECT_ROOT / "plots" / "ic_embeddings" / _dataset


# ── plot 1 : latent PCA ───────────────────────────────────────────────────────


def plot_latents(ic_means, save_dir):
    pca = PCA(n_components=2)
    emb = pca.fit_transform(ic_means)
    var = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(6, 6))
    if N_CONDITIONS > 0:
        for ci, name in enumerate(CONDITION_NAMES):
            idx = LABELS == ci
            ax.scatter(
                emb[idx, 0], emb[idx, 1], c=COLORS[ci], s=40, alpha=0.85, label=name
            )
        ax.legend(fontsize=10, loc="best")
    else:
        ax.scatter(emb[:, 0], emb[:, 1], s=40, alpha=0.85)

    ax.set_xlabel(f"PC1 ({var[0]:.1f}%)", fontsize=13)
    ax.set_ylabel(f"PC2 ({var[1]:.1f}%)", fontsize=13)
    ax.set_title(f"LFADS IC means — 2D PCA ({_dataset})", fontsize=14)
    fig.tight_layout()

    out = save_dir / "lfads_latent_pca.svg"
    fig.savefig(out, format="svg", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"  Saved: {out}")


# ── plot 2 : confusion matrix ────────────────────────────────────────────────


def plot_confusion_matrix(ic_means, save_dir):
    if N_CONDITIONS < 2:
        print("  [SKIP] confusion matrix — fewer than 2 conditions")
        return

    X_tr, X_te, y_tr, y_te = train_test_split(
        ic_means, LABELS, test_size=0.4, random_state=42, stratify=LABELS
    )
    clf = LogisticRegression(max_iter=1000, solver="lbfgs")
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    cm = confusion_matrix(y_te, y_pred)

    split_accs = []
    for seed in range(20):
        X_tr2, X_te2, y_tr2, y_te2 = train_test_split(
            ic_means, LABELS, test_size=0.4, random_state=seed, stratify=LABELS
        )
        c = LogisticRegression(max_iter=1000)
        c.fit(X_tr2, y_tr2)
        split_accs.append(accuracy_score(y_te2, c.predict(X_te2)))

    fig, ax = plt.subplots(figsize=(7, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(N_CONDITIONS))
    ax.set_yticks(range(N_CONDITIONS))
    ax.set_xticklabels(CONDITION_NAMES, rotation=45, ha="right", fontsize=13)
    ax.set_yticklabels(CONDITION_NAMES, fontsize=13)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="black",
                fontsize=13,
            )
    ax.set_title(
        f"LFADS IC embeddings ({_dataset})\n"
        f"Accuracy: {acc:.2f}  (mean±sem: "
        f"{np.mean(split_accs):.3f}±{np.std(split_accs)/np.sqrt(len(split_accs)):.3f})",
        fontsize=13,
    )
    ax.set_xlabel("Predicted", fontsize=13)
    ax.set_ylabel("True", fontsize=13)
    fig.colorbar(im, ax=ax).ax.tick_params(labelsize=11)
    fig.tight_layout()

    out = save_dir / "lfads_confusion_matrix.svg"
    fig.savefig(out, format="svg", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"  Saved: {out}  (accuracy={acc:.2f})")


# ── plot 3 : per-trial R² bar plot ───────────────────────────────────────────


def plot_r2(trial_r2, save_dir):
    trial_r2 = np.array(trial_r2)

    if N_CONDITIONS >= 2:
        r2_by_cond = [trial_r2[LABELS == ci] for ci in range(N_CONDITIONS)]
        means = [v.mean() for v in r2_by_cond]
        sems = [v.std() / np.sqrt(len(v)) for v in r2_by_cond]

        fig, ax = plt.subplots(figsize=(max(5, N_CONDITIONS * 0.9), 5))
        x = np.arange(N_CONDITIONS)
        ax.bar(
            x, means, yerr=sems, capsize=4, color=COLORS, edgecolor="black", alpha=0.85
        )
        ax.set_xticks(x)
        ax.set_xticklabels(CONDITION_NAMES, rotation=30, ha="right", fontsize=12)
        ax.set_ylabel("R² (reconstruction)", fontsize=12)
        ax.set_title(
            f"LFADS reconstruction R² per condition ({_dataset})\n"
            f"Overall: {trial_r2.mean():.4f} ± {trial_r2.std():.4f}",
            fontsize=13,
        )
        low = max(0, min(means) - 5 * max(sems))
        ax.set_ylim(low, min(1.005, max(means) + 5 * max(sems) + 0.01))
        fig.tight_layout()
        out = save_dir / "lfads_r2_by_condition.svg"
        fig.savefig(out, format="svg", dpi=300, bbox_inches="tight", transparent=True)
        plt.close(fig)
        print(f"  Saved: {out}")

    # Overall single-bar summary
    fig2, ax2 = plt.subplots(figsize=(3, 5))
    ax2.bar(
        [0],
        [trial_r2.mean()],
        yerr=[trial_r2.std()],
        capsize=4,
        color="#7a7c7d",
        edgecolor="black",
    )
    ax2.set_xticks([0])
    ax2.set_xticklabels(["LFADS"], fontsize=12)
    ax2.set_ylabel("R² (reconstruction)", fontsize=12)
    ax2.set_title(f"LFADS {_dataset}", fontsize=13)
    low2 = max(0, trial_r2.mean() - 10 * trial_r2.std())
    ax2.set_ylim(low2, min(1.005, trial_r2.mean() + 10 * trial_r2.std() + 0.001))
    fig2.tight_layout()
    out2 = save_dir / "lfads_r2_barplot.svg"
    fig2.savefig(out2, format="svg", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig2)
    print(f"  Saved: {out2}")


# ── main ─────────────────────────────────────────────────────────────────────


def main():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading LFADS model...")
    model, train_dl = load_model_and_dataloader()

    print("Extracting IC means and computing R²...")
    ic_means, trial_r2, _, _ = extract_ic_and_r2(model, train_dl, DEVICE)
    print(
        f"  IC means: {ic_means.shape}  |  R²: {np.mean(trial_r2):.4f} ± {np.std(trial_r2):.4f}"
    )

    print("\nGenerating plots:")
    plot_latents(ic_means, SAVE_DIR)
    plot_confusion_matrix(ic_means, SAVE_DIR)
    plot_r2(trial_r2, SAVE_DIR)
    print("\nDone.")


if __name__ == "__main__":
    main()
