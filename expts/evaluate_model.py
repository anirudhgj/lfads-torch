"""
Evaluate a trained LFADS model on train and validation data,
reporting overall reconstruction loss and R2 score.
"""

import sys
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import torch
from hydra.utils import instantiate

# Add the project root to the path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from lfads_torch.metrics import r2_score
from lfads_torch.utils import flatten

# ---------- CONFIG ----------
CKPT_PATH = Path(
    "/home/anigj/projects/aip-mperich/anigj/lfads-torch/runs/"
    "lfads-torch-syn/syn_rate/260407_synRate/lightning_checkpoints/last.ckpt"
)
DATA_PATH = "/project/6102303/anigj/lfads-torch/data/syn_data.h5"
CONFIGS_DIR = "/project/6102303/anigj/lfads-torch/configs"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model dimensions: 211 time steps, 200 neurons
N_NEURONS = 200
N_TIME = 211
# ----------------------------


def evaluate_split(model, dataloader, split_name):
    """
    Run the model on all batches and return mean recon loss and R2 score.
    """
    model.eval()
    hps = model.hparams

    all_recon_loss = []
    all_preds = []
    all_truth = []

    with torch.no_grad():
        for batch in dataloader:
            sess_batch, _ = batch
            # Move all tensors to device
            sess_batch = sess_batch._replace(
                **{
                    field: getattr(sess_batch, field).to(DEVICE)
                    for field in sess_batch._fields
                }
            )

            # Forward pass using posterior mean (no sampling)
            output = model.forward(
                {0: sess_batch}, sample_posteriors=False, output_means=False
            )

            # Reconstruction loss (elementwise, then averaged)
            recon_loss = model.recon[0].compute_loss(
                sess_batch.recon_data, output[0].output_params
            )
            if hps.recon_reduce_mean:
                all_recon_loss.append(recon_loss.mean().item())
            else:
                all_recon_loss.append(torch.sum(recon_loss, dim=(1, 2)).mean().item())

            # Collect predictions vs. observed spike data for R2
            pred_means = model.recon[0].compute_means(output[0].output_params)
            all_preds.append(pred_means.cpu())
            all_truth.append(sess_batch.recon_data.cpu())

    mean_loss = sum(all_recon_loss) / len(all_recon_loss)

    preds = torch.cat(all_preds, dim=0)
    truth = torch.cat(all_truth, dim=0)
    r2 = r2_score(preds, truth).item()

    num_neurons_to_plot = 5

    fig, axes = plt.subplots(
        num_neurons_to_plot, 1, figsize=(12, 3 * num_neurons_to_plot), sharex=True
    )

    print(preds.shape, truth.shape)
    for i in range(num_neurons_to_plot):
        # Select the i-th neuron
        p = preds[0, :, i].cpu().numpy()
        t = truth[0, :, i].cpu().numpy()

        axes[i].plot(t, label="Truth", color="black", alpha=0.6)
        axes[i].plot(p, label="Preds", color="crimson", linestyle="--", alpha=0.8)

        axes[i].set_title(f"Neuron {i}")
        axes[i].set_ylabel("Activity")
        axes[i].legend(loc="upper right")

    axes[-1].set_xlabel("Time Steps")
    plt.tight_layout()

    # Save the plot
    plt.savefig("neuron_predictions.png", dpi=300)
    plt.show()

    print(f"  [{split_name:20s}]  recon loss: {mean_loss:.6f}  |  R2: {r2:.4f}")
    return mean_loss, r2


def main():
    # Instantiate model and datamodule via Hydra (mirrors run_model.py)
    overrides = flatten(
        {
            "model": "syn_rate",
            "datamodule": "syn_rate",
            "datamodule.datafile_pattern": DATA_PATH,
            "datamodule.batch_size": 256,
            "model.encod_data_dim": N_NEURONS,
            "model.encod_seq_len": N_TIME,
            "model.recon_seq_len": N_TIME,
        }
    )
    overrides = [f"{k}={v}" for k, v in overrides.items()]

    with hydra.initialize_config_dir(config_dir=CONFIGS_DIR, job_name="evaluate"):
        config = hydra.compose(config_name="single.yaml", overrides=overrides)

    datamodule = instantiate(config.datamodule, _convert_="all")
    model = instantiate(config.model)

    # Load trained weights from checkpoint
    print(f"Loading checkpoint: {CKPT_PATH}")
    state_dict = torch.load(str(CKPT_PATH), map_location=DEVICE)["state_dict"]
    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()
    print(f"Model loaded. Running on: {DEVICE}\n")

    # Set up the datamodule
    datamodule.setup()
    pred_dls = datamodule.predict_dataloader()
    session_dls = pred_dls[0]  # single session

    print("Evaluation results:")
    print("-" * 60)
    evaluate_split(model, session_dls["train"], "train")
    evaluate_split(model, session_dls["valid"], "valid")
    print("-" * 60)


if __name__ == "__main__":
    main()
