#!/usr/bin/env python3
"""Generate NASCAR synthetic dataset and save in LFADS HDF5 format.

The NASCAR dataset (Linderman et al., AISTATS 2017) is a 2D switching
linear dynamical system with 4 regimes projected to D_obs dimensions.

Output HDF5 keys (required by BasicDataModule):
  train_encod_data  (n_train_trials, seq_len, D_obs)
  train_recon_data  (n_train_trials, seq_len, D_obs)
  valid_encod_data  (n_valid_trials, seq_len, D_obs)
  valid_recon_data  (n_valid_trials, seq_len, D_obs)

Also saves ground-truth latents for post-hoc evaluation:
  train_true_x  (n_train_trials, seq_len, 2)
  train_true_z  (n_train_trials, seq_len)
  valid_true_x  (n_valid_trials, seq_len, 2)
  valid_true_z  (n_valid_trials, seq_len)
"""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

# --------------- configurable parameters ---------------
T_TRAIN = 1398
T_TEST = 400
D_OBS = 10
SEQ_LEN = 100
STRIDE = 10
SEED = 42
OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "nascar.h5"
# -------------------------------------------------------

KOPOP_DIR = Path("/home/anigj/projects/aip-mperich/anigj/kopop")
for _p in [str(KOPOP_DIR), str(KOPOP_DIR / "baselines")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from baselines.datasets import generate_nascar  # noqa: E402


def window_array(arr: np.ndarray, seq_len: int, stride: int) -> np.ndarray:
    """Window (T, F) into (N_windows, seq_len, F)."""
    T, F = arr.shape
    n = (T - seq_len) // stride + 1
    idx = np.arange(n)[:, None] * stride + np.arange(seq_len)[None, :]
    return arr[idx]


def main() -> None:
    print(
        f"Generating NASCAR data  T_train={T_TRAIN}  T_test={T_TEST}  "
        f"D_obs={D_OBS}  seed={SEED}"
    )
    d = generate_nascar(
        T_train=T_TRAIN,
        T_test=T_TEST,
        D_obs=D_OBS,
        seed=SEED,
        train_segment_len=T_TRAIN,  # single segment — T_TRAIN is short
    )

    train_obs = window_array(d["y_train"], SEQ_LEN, STRIDE)
    train_x = window_array(d["x_train"], SEQ_LEN, STRIDE)
    train_z = window_array(d["z_train"][:, np.newaxis], SEQ_LEN, STRIDE)[:, :, 0]

    valid_obs = window_array(d["y_test"], SEQ_LEN, STRIDE)
    valid_x = window_array(d["x_test"], SEQ_LEN, STRIDE)
    valid_z = window_array(d["z_test"][:, np.newaxis], SEQ_LEN, STRIDE)[:, :, 0]

    print(
        f"  train trials={train_obs.shape[0]}  valid trials={valid_obs.shape[0]}  "
        f"seq_len={SEQ_LEN}  D_obs={D_OBS}"
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(OUT_PATH, "w") as f:
        f.create_dataset("train_encod_data", data=train_obs.astype(np.float32))
        f.create_dataset("train_recon_data", data=train_obs.astype(np.float32))
        f.create_dataset("valid_encod_data", data=valid_obs.astype(np.float32))
        f.create_dataset("valid_recon_data", data=valid_obs.astype(np.float32))
        f.create_dataset("train_true_x", data=train_x.astype(np.float32))
        f.create_dataset("train_true_z", data=train_z.astype(np.int32))
        f.create_dataset("valid_true_x", data=valid_x.astype(np.float32))
        f.create_dataset("valid_true_z", data=valid_z.astype(np.int32))
        f.attrs["T_train"] = T_TRAIN
        f.attrs["T_test"] = T_TEST
        f.attrs["D_obs"] = D_OBS
        f.attrs["seq_len"] = SEQ_LEN
        f.attrs["stride"] = STRIDE
        f.attrs["seed"] = SEED

    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
