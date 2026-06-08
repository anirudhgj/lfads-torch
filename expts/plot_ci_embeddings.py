"""
Produce two plots for LFADS CI (controller input) embeddings:
  1. PCA of time-averaged CI colored by condition
  2. Confusion matrix from logistic regression on CI means

CI is the output of the bidirectional CI encoder, shape (B, T, ci_enc_dim * 2).
Trials are represented by their time-average: (B, ci_enc_dim * 2).
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
import numpy as np
import torch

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
    load_model_and_dataloader,
)

_dataset = __import__("os").environ.get("LFADS_DATASET", "syn")
SAVE_DIR = PROJECT_ROOT / "plots" / "ci_embeddings" / _dataset


# ── extraction ────────────────────────────────────────────────────────────────


def extract_ci_means(model, dataloader, device):
    """Return time-averaged CI per trial: (N, ci_enc_dim * 2), or None if no controller."""
    all_ci = []
    with torch.no_grad():
        for batch in dataloader:
            sb, _ = batch
            sb = sb._replace(**{f: getattr(sb, f).to(device) for f in sb._fields})
            encod = model.readin[0](sb.encod_data)
            _, _, ci = model.encoder(encod)  # (B, T, ci_enc_dim * 2)
            if ci.shape[-1] == 0:
                return None  # no controller
            all_ci.append(ci.mean(dim=1).cpu().numpy())  # (B, ci_enc_dim * 2)
    return np.concatenate(all_ci, axis=0)


# ── plot 1 : CI latent PCA ────────────────────────────────────────────────────


def plot_latents(ci_means, save_dir):
    pca = PCA(n_components=2)
    emb = pca.fit_transform(ci_means)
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
    ax.set_title(f"LFADS CI means (time-avg) — 2D PCA ({_dataset})", fontsize=14)
    fig.tight_layout()

    out = save_dir / "lfads_ci_pca.svg"
    fig.savefig(out, format="svg", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"  Saved: {out}")


# ── plot 2 : CI confusion matrix ──────────────────────────────────────────────


def plot_confusion_matrix(ci_means, save_dir):
    if N_CONDITIONS < 2:
        print("  [SKIP] confusion matrix — fewer than 2 conditions")
        return

    split_accs = []
    for seed in range(20):
        X_tr, X_te, y_tr, y_te = train_test_split(
            ci_means, LABELS, test_size=0.4, random_state=seed, stratify=LABELS
        )
        c = LogisticRegression(max_iter=1000)
        c.fit(X_tr, y_tr)
        split_accs.append(accuracy_score(y_te, c.predict(X_te)))

    X_tr, X_te, y_tr, y_te = train_test_split(
        ci_means, LABELS, test_size=0.4, random_state=42, stratify=LABELS
    )
    clf = LogisticRegression(max_iter=1000, solver="lbfgs")
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    cm = confusion_matrix(y_te, y_pred)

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
        f"LFADS CI embeddings ({_dataset})\n"
        f"Accuracy: {acc:.2f}  (mean±sem: "
        f"{np.mean(split_accs):.3f}±{np.std(split_accs)/np.sqrt(len(split_accs)):.3f})",
        fontsize=13,
    )
    ax.set_xlabel("Predicted", fontsize=13)
    ax.set_ylabel("True", fontsize=13)
    fig.colorbar(im, ax=ax).ax.tick_params(labelsize=11)
    fig.tight_layout()

    out = save_dir / "lfads_ci_confusion_matrix.svg"
    fig.savefig(out, format="svg", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"  Saved: {out}  (accuracy={acc:.2f})")


# ── main ─────────────────────────────────────────────────────────────────────


def main():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading LFADS model...")
    model, train_dl = load_model_and_dataloader()

    print("Extracting CI means (time-averaged)...")
    ci_means = extract_ci_means(model, train_dl, DEVICE)
    if ci_means is None:
        print("  [SKIP] model has no controller (co_dim=0) — nothing to plot.")
        return
    print(f"  CI means: {ci_means.shape}")

    print("\nGenerating plots:")
    plot_latents(ci_means, SAVE_DIR)
    plot_confusion_matrix(ci_means, SAVE_DIR)
    print("\nDone.")


if __name__ == "__main__":
    main()
