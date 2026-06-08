"""
IC perturbation experiment for the LFADS model.

For each training trial the IC mean is perturbed in random directions with
varying magnitudes (scaled by IC std). R² between the resulting reconstruction
and the true neural data quantifies how load-bearing the IC representation is.

Mirrors CLwithHN/baselines/expts/plot_perturbation_expts.py for LFADS.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.lfads_utils import DEVICE, extract_ic_and_r2, load_model_and_dataloader

_dataset = __import__("os").environ.get("LFADS_DATASET", "syn")
SAVE_DIR = (
    Path(__file__).resolve().parents[1] / "plots" / "perturbation_plots" / _dataset
)


def sample_uniform_directions(dim, num_samples):
    """Sample unit vectors uniformly on the dim-dimensional hypersphere."""
    vecs = torch.randn(num_samples, dim)
    vecs /= torch.norm(vecs, dim=1, keepdim=True)
    return vecs


def _extract_ci_and_truth(model, dataloader, device):
    """Return per-trial (ci, ext_input, truth) tensors/arrays from the dataloader."""
    all_ci, all_ext, all_truth = [], [], []
    with torch.no_grad():
        for batch in dataloader:
            sb, _ = batch
            sb = sb._replace(**{f: getattr(sb, f).to(device) for f in sb._fields})
            encod = model.readin[0](sb.encod_data)
            _, _, ci = model.encoder(encod)
            all_ci.append(ci.cpu() if ci is not None else None)
            all_ext.append(sb.ext_input.cpu())
            all_truth.append(sb.recon_data.cpu().numpy())

    truth = np.concatenate(all_truth, axis=0)
    ext_all = torch.cat(all_ext, dim=0)
    ci_all = torch.cat(all_ci, dim=0) if all_ci[0] is not None else None
    return ci_all, ext_all, truth


def _decode_with_ic_batch(model, ic_batch, ci_single, ext_single, device):
    """
    Decode a batch of ICs using one trial's CI and ext_input.

    ic_batch  : (D, ic_dim) on device
    ci_single : (1, T, ci_dim) or None
    ext_single: (1, T, ext_dim)
    Returns   : (D, T, N_neurons) numpy array of predicted means
    """
    D = ic_batch.shape[0]
    ci_rep = ci_single.expand(D, -1, -1).to(device) if ci_single is not None else None
    ext_rep = ext_single.expand(D, -1, -1).to(device)
    with torch.no_grad():
        *_, factors = model.decoder(ic_batch, ci_rep, ext_rep, sample_posteriors=False)
        op = model.readout[0](factors)
        op = model.recon[0].reshape_output_params(op)
        pred_means = model.recon[0].compute_means(op)
    return pred_means.cpu().numpy()


def calculate_perturbed_r2(
    model, ic_means, truth, ci_all, ext_all, magnitudes, directions_per_mag, device
):
    """
    For each trial perturb its IC mean and measure reconstruction R².

    Returns: torch.Tensor of shape (N_trials, n_magnitudes, directions_per_mag)
    """
    N, ic_dim = ic_means.shape
    emb_var = float(np.var(ic_means, axis=0, ddof=0).mean())
    results = []

    for i in tqdm(range(N), desc="Perturbing ICs"):
        original = torch.tensor(ic_means[i], dtype=torch.float32, device=device)
        gt = truth[i]  # (T, N_neurons)
        ci_i = ci_all[i : i + 1] if ci_all is not None else None  # (1, T, ci_dim)
        ext_i = ext_all[i : i + 1]  # (1, T, ext_dim)

        trial_scores = []
        for mag in magnitudes:
            scaled_mag = mag * emb_var
            dirs = sample_uniform_directions(ic_dim, directions_per_mag).to(device)
            perturbed = original.unsqueeze(0) + scaled_mag * dirs  # (D, ic_dim)
            preds = _decode_with_ic_batch(
                model, perturbed, ci_i, ext_i, device
            )  # (D, T, N)
            r2s = [
                r2_score(gt.flatten(), preds[d].flatten())
                for d in range(directions_per_mag)
            ]
            trial_scores.append(r2s)

        results.append(trial_scores)

    return torch.tensor(results)  # (N, n_mags, directions_per_mag)


def main(args):
    device = args.device
    magnitudes = [0, 1.0, 5.0, 10.0, 15.0, 20.0, 30.0]
    directions_per_mag = 100

    print("Loading model...")
    model, train_dl = load_model_and_dataloader(device=device)

    print("Extracting IC means...")
    ic_means, _, _, _ = extract_ic_and_r2(model, train_dl, device)

    print("Extracting CI and ground truth...")
    ci_all, ext_all, truth = _extract_ci_and_truth(model, train_dl, device)

    print(
        f"Running perturbation experiment "
        f"({len(ic_means)} trials, {len(magnitudes)} magnitudes, {directions_per_mag} dirs)..."
    )
    r2_perturbed = calculate_perturbed_r2(
        model, ic_means, truth, ci_all, ext_all, magnitudes, directions_per_mag, device
    )  # (N, n_mags, D)

    r2_mean = r2_perturbed.mean(dim=(0, 2))
    r2_std = r2_perturbed.std(dim=(0, 2))
    r2_ci = torch.clamp(1.96 * r2_std / (directions_per_mag**0.5), max=1.0)

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"r2_perturbed": r2_perturbed, "r2_mean": r2_mean, "r2_ci": r2_ci},
        SAVE_DIR / "perturbation_artifacts.pt",
    )
    print(f"Saved artifacts: {SAVE_DIR / 'perturbation_artifacts.pt'}")

    mag_labels = [str(m) for m in magnitudes]
    r2_mean_np = r2_mean.numpy()
    r2_ci_np = r2_ci.numpy()

    # ── line plot ─────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        magnitudes,
        r2_mean_np,
        yerr=r2_ci_np,
        fmt="o-",
        capsize=5,
        color="#5eb3d4",
        label=f"LFADS ({_dataset})",
    )
    ax.set_xlabel("Perturbation magnitude (× IC variance)", fontsize=12)
    ax.set_ylabel("Mean R² (reconstruction)", fontsize=12)
    ax.set_title(f"LFADS IC perturbation — {_dataset}", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out = SAVE_DIR / f"lfads_{_dataset}_perturbation.svg"
    fig.savefig(out, format="svg", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"Saved: {out}")

    # ── bar plot ──────────────────────────────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(9, 5))
    x_pos = np.arange(len(magnitudes))
    ax2.bar(
        x_pos,
        r2_mean_np,
        yerr=r2_ci_np,
        capsize=4,
        color="#5eb3d4",
        edgecolor="black",
        alpha=0.85,
        width=0.6,
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(mag_labels, fontsize=11)
    ax2.set_xlabel("Perturbation magnitude (× IC variance)", fontsize=12)
    ax2.set_ylabel("Mean R² (reconstruction)", fontsize=12)
    ax2.set_title(f"LFADS IC perturbation — {_dataset}", fontsize=13)
    ax2.set_ylim(max(0, r2_mean_np.min() - 5 * r2_ci_np.max()), 1.002)
    ax2.grid(True, axis="y", alpha=0.3)
    fig2.tight_layout()

    out2 = SAVE_DIR / f"lfads_{_dataset}_perturbation_barplot.svg"
    fig2.savefig(out2, format="svg", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig2)
    print(f"Saved: {out2}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default=DEVICE)
    main(parser.parse_args())
