"""
Logistic-regression classification on LFADS IC means + confusion matrix.
Mirrors CLwithHN/baselines/expts/plot_classification_cm.py for the LFADS model.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.lfads_utils import (
    CONDITION_NAMES,
    DEVICE,
    LABELS,
    N_CONDITIONS,
    extract_ic_and_r2,
    load_model_and_dataloader,
)

_dataset = __import__("os").environ.get("LFADS_DATASET", "syn")
SAVE_DIR = (
    Path(__file__).resolve().parents[1] / "plots" / "confusion_matrices" / _dataset
)


def compute_cm_and_accuracy(ic_means, n_splits=20):
    X_tr, X_te, y_tr, y_te = train_test_split(
        ic_means, LABELS, test_size=0.4, random_state=42, stratify=LABELS
    )
    clf = LogisticRegression(max_iter=1000, solver="lbfgs")
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    cm = confusion_matrix(y_te, y_pred)
    acc = accuracy_score(y_te, y_pred)

    split_accs = []
    for seed in range(n_splits):
        X_tr2, X_te2, y_tr2, y_te2 = train_test_split(
            ic_means, LABELS, test_size=0.4, random_state=seed, stratify=LABELS
        )
        c = LogisticRegression(max_iter=1000)
        c.fit(X_tr2, y_tr2)
        split_accs.append(accuracy_score(y_te2, c.predict(X_te2)))

    return cm, acc, y_te, y_pred, split_accs


def main(args):
    device = args.device
    print("Loading model...")
    model, train_dl = load_model_and_dataloader(device=device)

    print("Extracting IC means...")
    ic_means, _, _, _ = extract_ic_and_r2(model, train_dl, device)

    cm, acc, y_te, y_pred, split_accs = compute_cm_and_accuracy(ic_means)
    mean_acc = np.mean(split_accs)
    sem_acc = np.std(split_accs) / np.sqrt(len(split_accs))
    print(f"  Accuracy (fixed split): {acc:.3f}")
    print(f"  Accuracy (20 splits):   {mean_acc:.3f} ± {sem_acc:.3f}")

    # ── confusion matrix plot ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=10)
    ax.set_xticks(range(N_CONDITIONS))
    ax.set_yticks(range(N_CONDITIONS))
    ax.set_xticklabels(CONDITION_NAMES, rotation=45, ha="right", fontsize=14)
    ax.set_yticklabels(CONDITION_NAMES, fontsize=14)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="black",
                fontsize=14,
            )
    ax.set_title(
        f"LFADS IC embeddings — logistic regression\n"
        f"Accuracy: {acc:.2f}  (mean±SEM: {mean_acc:.3f}±{sem_acc:.3f})",
        fontsize=14,
    )
    ax.set_xlabel("Predicted label", fontsize=14)
    ax.set_ylabel("True label", fontsize=14)
    fig.colorbar(im, ax=ax).ax.tick_params(labelsize=12)
    fig.tight_layout()

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    out = SAVE_DIR / "lfads_syn_confusion_matrix.svg"
    fig.savefig(out, format="svg", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"Saved: {out}")

    # ── accuracy bar plot (single model) ──────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(3, 5))
    ax2.bar(
        [0],
        [mean_acc],
        yerr=[sem_acc],
        capsize=5,
        color="#7a7c7d",
        edgecolor="black",
        width=0.5,
    )
    ax2.set_xticks([0])
    ax2.set_xticklabels(["LFADS"], fontsize=12)
    ax2.set_ylabel("Classification accuracy", fontsize=12)
    ax2.set_title("LFADS syn", fontsize=13)
    ax2.set_ylim(0, 1.05)
    fig2.tight_layout()

    out2 = SAVE_DIR / "accuracy_syn_lfads_barplot.svg"
    fig2.savefig(out2, format="svg", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig2)
    print(f"Saved: {out2}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default=DEVICE)
    main(parser.parse_args())
