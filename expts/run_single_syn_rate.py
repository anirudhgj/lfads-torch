import os
import shutil
from datetime import datetime
from pathlib import Path

import h5py

from lfads_torch.run_model import run_model

# ---------- OPTIONS -----------
PROJECT_STR = "lfads-torch-syn"
DATASET_STR = "syn_rate"
RUN_TAG = datetime.now().strftime("%y%m%d") + "_synRate"
RUN_DIR = Path("runs") / PROJECT_STR / DATASET_STR / RUN_TAG
OVERWRITE = True
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "syn_data.h5"
# ------------------------------

assert DATA_PATH.exists(), (
    f"Data file not found at {DATA_PATH}. "
    "Run process_syn_data.py first to generate it."
)

# Read data dimensions from the H5 file
with h5py.File(DATA_PATH, "r") as f:
    n_trials, n_time, n_neurons = f["train_encod_data"].shape
    # Expected: n_time=211, n_neurons=200

print(f"Data: {n_trials} trials, {n_time} time steps, {n_neurons} neurons")

# Overwrite the directory if necessary
if RUN_DIR.exists() and OVERWRITE:
    shutil.rmtree(RUN_DIR)
RUN_DIR.mkdir(parents=True)
# Copy this script into the run directory
shutil.copyfile(__file__, RUN_DIR / Path(__file__).name)
# Switch to the `RUN_DIR` and train the model
os.chdir(RUN_DIR)
run_model(
    overrides={
        "datamodule": DATASET_STR,
        "model": DATASET_STR,
        "datamodule.datafile_pattern": str(DATA_PATH),
        "datamodule.batch_size": min(64, n_trials),
        "model.encod_data_dim": n_neurons,
        "model.encod_seq_len": n_time,
        "model.recon_seq_len": n_time,
        "logger.wandb_logger.project": PROJECT_STR,
        "logger.wandb_logger.name": RUN_TAG,
        "logger.wandb_logger.tags": [DATASET_STR],
        "trainer.max_epochs": 200,
    },
    config_path="../configs/single.yaml",
)
