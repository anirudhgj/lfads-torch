"""Shared utilities for LFADS IC-embedding plot scripts."""

import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import h5py
import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from sklearn.metrics import r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from lfads_torch.utils import flatten

# ── per-dataset configs ───────────────────────────────────────────────────────
_DATASET_CONFIGS = {
    "syn": {
        "condition_names": ["sine", "decay", "cosine", "ramp", "fp", "square"],
        "n_per_cond": 25,
        "colors": ["#FF0000", "#0000FF", "#008000", "#FFA500", "#800080", "#00FFFF"],
        "model_cfg": "syn_rate",
        "datamodule_cfg": "syn_rate",
    },
    "mihili": {
        "condition_names": [],  # loaded from HDF5 at runtime
        "n_per_cond": None,
        "colors": [],
        "model_cfg": "mihili",
        "datamodule_cfg": "mihili",
    },
}

# ── resolve from env vars (set by run_all_plots.sh) ──────────────────────────
_dataset = os.environ.get("LFADS_DATASET", "syn")
_ds_cfg = _DATASET_CONFIGS[_dataset]

CKPT_PATH = Path(
    os.environ.get(
        "LFADS_CKPT",
        "/home/anigj/projects/aip-mperich/anigj/lfads-torch/runs/"
        "lfads-torch-syn/syn_rate/260407_synRate/lightning_checkpoints/last.ckpt",
    )
)
DATA_PATH = os.environ.get("LFADS_DATA", str(PROJECT_ROOT / "data/syn_data.h5"))
CONFIGS_DIR = str(PROJECT_ROOT / "configs")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _auto_colors(n):
    """Generate n distinct hex colors from matplotlib tab10/tab20."""
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("tab10" if n <= 10 else "tab20")
    return [
        "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))
        for r, g, b, *_ in [cmap(i) for i in range(n)]
    ]


def _load_conditions_from_h5(data_path):
    """Return (labels_array, condition_names_list) from HDF5 if present, else (None, None)."""
    try:
        with h5py.File(data_path, "r") as f:
            if "train_condition_labels" not in f:
                return None, None
            labels = f["train_condition_labels"][:]
            raw = f.attrs.get("condition_names", "[]")
            names = json.loads(raw) if isinstance(raw, str) else list(raw)
            names = [str(n) for n in names]
            return labels.astype(np.int32), names
    except Exception:
        return None, None


# ── resolve condition info: HDF5 takes precedence over hardcoded config ───────
_h5_labels, _h5_names = _load_conditions_from_h5(DATA_PATH)

if _h5_labels is not None:
    LABELS = _h5_labels
    CONDITION_NAMES = _h5_names
    N_CONDITIONS = len(CONDITION_NAMES)
    _counts = np.bincount(LABELS[LABELS >= 0])
    N_PER_COND = int(_counts[0]) if len(set(_counts)) == 1 else None
    COLORS = _ds_cfg["colors"] if _ds_cfg["colors"] else _auto_colors(N_CONDITIONS)
else:
    CONDITION_NAMES = _ds_cfg["condition_names"]
    N_CONDITIONS = len(CONDITION_NAMES)
    N_PER_COND = _ds_cfg["n_per_cond"] or 0
    LABELS = np.array([c for c in range(N_CONDITIONS) for _ in range(N_PER_COND)])
    COLORS = _ds_cfg["colors"]


# ── model helpers ─────────────────────────────────────────────────────────────


def load_model_and_dataloader(
    ckpt_path=None, data_path=None, device=DEVICE, batch_size=256
):
    ckpt_path = ckpt_path or CKPT_PATH
    data_path = data_path or DATA_PATH
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    hp = ckpt["hyper_parameters"]

    scalar_keys = [
        "encod_data_dim",
        "encod_seq_len",
        "recon_seq_len",
        "ext_input_dim",
        "ic_enc_seq_len",
        "ic_enc_dim",
        "ci_enc_dim",
        "ci_lag",
        "con_dim",
        "co_dim",
        "ic_dim",
        "gen_dim",
        "fac_dim",
        "dropout_rate",
        "ic_post_var_min",
        "cell_clip",
        "loss_scale",
        "recon_reduce_mean",
    ]
    od = {
        "model": _ds_cfg["model_cfg"],
        "datamodule": _ds_cfg["datamodule_cfg"],
        "datamodule.datafile_pattern": data_path,
        "datamodule.batch_size": batch_size,
    }
    for k in scalar_keys:
        if k in hp:
            od[f"model.{k}"] = hp[k]

    overrides = [f"{k}={v}" for k, v in flatten(od).items()]
    with hydra.initialize_config_dir(
        config_dir=CONFIGS_DIR, version_base=None, job_name="lfads_plot"
    ):
        config = hydra.compose(config_name="single.yaml", overrides=overrides)

    dm = instantiate(config.datamodule, _convert_="all")
    model = instantiate(config.model)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()
    dm.setup()
    train_dl = dm.predict_dataloader()[0]["train"]
    return model, train_dl


def extract_ic_and_r2(model, dataloader, device=DEVICE):
    """Return IC means (N, ic_dim), per-trial R² list, and raw truth/pred arrays."""
    all_ic, all_preds, all_truth = [], [], []
    with torch.no_grad():
        for batch in dataloader:
            sb, _ = batch
            sb = sb._replace(**{f: getattr(sb, f).to(device) for f in sb._fields})
            out = model.forward({0: sb}, sample_posteriors=False, output_means=True)
            all_ic.append(out[0].ic_mean.cpu().numpy())
            all_preds.append(out[0].output_params.cpu().numpy())
            all_truth.append(sb.recon_data.cpu().numpy())

    ic_means = np.concatenate(all_ic, axis=0)
    preds = np.concatenate(all_preds, axis=0)
    truth = np.concatenate(all_truth, axis=0)
    n = preds.shape[0]
    trial_r2 = [r2_score(truth[i].flatten(), preds[i].flatten()) for i in range(n)]
    return ic_means, trial_r2, preds, truth


def reconstruct_with_ic(model, dataloader, custom_ic, device=DEVICE):
    """
    Run a forward pass replacing the encoder IC mean with `custom_ic`
    (shape: (1, ic_dim) or (ic_dim,)).
    Returns reconstructed means and truth, both (N_trials, T, N_neurons).
    """
    custom_ic = torch.tensor(custom_ic, dtype=torch.float32, device=device)
    if custom_ic.dim() == 1:
        custom_ic = custom_ic.unsqueeze(0)

    all_preds, all_truth = [], []
    with torch.no_grad():
        for batch in dataloader:
            sb, _ = batch
            sb = sb._replace(**{f: getattr(sb, f).to(device) for f in sb._fields})
            B = sb.encod_data.shape[0]

            encod = model.readin[0](sb.encod_data)
            _, _, ci = model.encoder(encod)
            ic_forced = custom_ic.expand(B, -1)

            *_, factors = model.decoder(
                ic_forced, ci, sb.ext_input, sample_posteriors=False
            )

            op = model.readout[0](factors)
            op = model.recon[0].reshape_output_params(op)
            pred_means = model.recon[0].compute_means(op)

            all_preds.append(pred_means.cpu().numpy())
            all_truth.append(sb.recon_data.cpu().numpy())

    return np.concatenate(all_preds, axis=0), np.concatenate(all_truth, axis=0)
