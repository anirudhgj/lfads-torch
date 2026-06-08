import argparse
import json
import os
import sys

import numpy as np

base_dir = os.popen("git rev-parse --show-toplevel").read()[:-1]
sys.path.append(os.path.join(base_dir))

data_path = "/home/anigj/projects/aip-mperich/anigj/CLwithHN"
sys.path.append(os.path.join(data_path))
sys.path.append(os.path.join(data_path, "src"))

import data_utils as du
import h5py

_DEFAULT_OUTPUTS = {
    "syn": os.path.join(base_dir, "data", "syn_data.h5"),
    "mihili": os.path.join(base_dir, "data", "monkey_m_exe.h5"),
    "chewie": os.path.join(base_dir, "data", "monkey_c_exe.h5"),
}

parser = argparse.ArgumentParser()
parser.add_argument(
    "--data_type",
    type=str,
    choices=["syn", "mihili", "chewie"],
    default="syn",
)
parser.add_argument(
    "--output",
    default=None,
    help="Path to output .h5 file. Defaults to data/<dataset>.h5",
)
args = parser.parse_args()
save_path = args.output or _DEFAULT_OUTPUTS[args.data_type]

train_data_list, train_name_list, test_data_list, test_name_list = du.get_data(
    f"hnet_{args.data_type}",
    base_dir=data_path,
    period="execution",
)

# Stack trials: raw Adata shape is (n_neurons, n_time) per trial
# Transpose to LFADS format: (n_trials, n_time, n_neurons)
train_data = np.array([i["Adata"] for i in train_data_list]).transpose(0, 2, 1)
test_data = np.array([i["Adata"] for i in test_data_list]).transpose(0, 2, 1)

print(f"train_data shape: {train_data.shape}  (trials, time, neurons)")
print(f"test_data  shape: {test_data.shape}  (trials, time, neurons)")

# Encode condition labels as integers
unique_names = sorted(set(train_name_list))
name_to_idx = {n: i for i, n in enumerate(unique_names)}
train_labels = np.array([name_to_idx[n] for n in train_name_list], dtype=np.int32)
test_labels = np.array([name_to_idx.get(n, -1) for n in test_name_list], dtype=np.int32)

print(f"Conditions ({len(unique_names)}): {unique_names}")
print(
    f"Trials per condition: { {n: int((train_labels == i).sum()) for i, n in enumerate(unique_names)} }"
)

os.makedirs(os.path.dirname(save_path), exist_ok=True)
with h5py.File(save_path, "w") as f:
    f.create_dataset("train_encod_data", data=train_data.astype(np.float32))
    f.create_dataset("train_recon_data", data=train_data.astype(np.float32))
    f.create_dataset("train_truth", data=train_data.astype(np.float32))
    f.create_dataset("conversion_factor", data=np.float32(1.0))
    f.create_dataset("valid_encod_data", data=test_data.astype(np.float32))
    f.create_dataset("valid_recon_data", data=test_data.astype(np.float32))
    f.create_dataset("valid_truth", data=test_data.astype(np.float32))
    f.create_dataset("test_encod_data", data=test_data.astype(np.float32))
    f.create_dataset("train_condition_labels", data=train_labels)
    f.create_dataset("test_condition_labels", data=test_labels)
    f.attrs["condition_names"] = json.dumps(unique_names)

print(f"Saved to {save_path}")
