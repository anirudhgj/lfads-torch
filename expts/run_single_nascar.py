import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import h5py

from lfads_torch.run_model import run_model

# ---------- OPTIONS -----------
PROJECT_STR = "lfads-torch-nascar"
DATASET_STR = "nascar"
RUN_TAG = datetime.now().strftime("%y%m%d") + "_nascar"
RUN_DIR = Path("runs") / PROJECT_STR / DATASET_STR / RUN_TAG
OVERWRITE = True
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "nascar.h5"
PROCESS_SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "process_nascar_data.py"
)
# ------------------------------

if not DATA_PATH.exists():
    print(f"Data not found at {DATA_PATH}. Generating...")
    subprocess.run([sys.executable, str(PROCESS_SCRIPT)], check=True)
    print("Data generation complete.")

with h5py.File(DATA_PATH, "r") as f:
    n_trials, n_time, n_neurons = f["train_encod_data"].shape

print(f"Data: {n_trials} trials, {n_time} time steps, {n_neurons} dims")

if RUN_DIR.exists() and OVERWRITE:
    shutil.rmtree(RUN_DIR)
RUN_DIR.mkdir(parents=True)
shutil.copyfile(__file__, RUN_DIR / Path(__file__).name)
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
        "trainer.max_epochs": 500,
    },
    config_path="../configs/single.yaml",
)
