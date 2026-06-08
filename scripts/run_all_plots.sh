#!/bin/bash
# Run all LFADS analysis plots for a given dataset.
#
# Usage:
#   bash scripts/run_all_plots.sh syn
#   bash scripts/run_all_plots.sh syn /path/to/last.ckpt
#   bash scripts/run_all_plots.sh syn /path/to/last.ckpt cpu
#   bash scripts/run_all_plots.sh mihili /path/to/last.ckpt cuda
#
# Arguments:
#   $1  dataset name: syn | mihili  (required)
#   $2  checkpoint path             (optional — auto-discovers latest)
#   $3  device: cuda | cpu          (optional — defaults to cuda)


set -euo pipefail

DATASET=${1:?"Usage: $0 <dataset> [ckpt_path] [device]"}
CKPT_OVERRIDE=${2:-""}
DEVICE=${3:-"cuda"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
EXPTS_DIR="$PROJECT_ROOT/expts"

# Activate venv if present
VENV="$PROJECT_ROOT/.venv/bin/activate"
if [ -f "$VENV" ]; then
    source "$VENV"
fi

# ── Dataset configs ───────────────────────────────────────────────────────────
# To add a new dataset:
#   1. Add a case block below with LFADS_DATA and CKPT_GLOB
#   2. Add its entry to _DATASET_CONFIGS in expts/lfads_utils.py
#   3. Add configs/model/<name>.yaml and configs/datamodule/<name>.yaml

case "$DATASET" in
    syn)
        export LFADS_DATA="$PROJECT_ROOT/data/syn_data.h5"
        CKPT_GLOB="$PROJECT_ROOT/expts/runs/lfads-torch-syn/syn_rate/*/lightning_checkpoints/last.ckpt"
        ;;
    mihili)
        export LFADS_DATA="$PROJECT_ROOT/data/monkey_m_exe.h5"
        CKPT_GLOB="$PROJECT_ROOT/expts/runs/lfads-torch-mihili/mihili/*/lightning_checkpoints/last.ckpt"
        # NOTE: add configs/model/mihili.yaml and configs/datamodule/mihili.yaml,
        # and fill in condition_names/n_per_cond/colors in expts/lfads_utils.py
        ;;
    *)
        echo "Unknown dataset: '$DATASET'"
        echo "Supported: syn, mihili"
        echo "To add a new dataset, see the case block in this script."
        exit 1
        ;;
esac

export LFADS_DATASET="$DATASET"

# ── Resolve checkpoint ────────────────────────────────────────────────────────
if [ -n "$CKPT_OVERRIDE" ]; then
    export LFADS_CKPT="$CKPT_OVERRIDE"
else
    export LFADS_CKPT
    LFADS_CKPT=$(ls -t $CKPT_GLOB 2>/dev/null | head -1 || true)
    if [ -z "$LFADS_CKPT" ]; then
        echo "ERROR: No checkpoint found for dataset '$DATASET'."
        echo "  Expected glob: $CKPT_GLOB"
        echo "  Train a model first, or pass the checkpoint path as \$2."
        exit 1
    fi
fi

echo "====================================================="
echo "Dataset    : $DATASET"
echo "Checkpoint : $LFADS_CKPT"
echo "Data       : $LFADS_DATA"
echo "Device     : $DEVICE"
echo "====================================================="
echo ""

# ── Helper ────────────────────────────────────────────────────────────────────
run_plot() {
    local script="$1"
    local extra_args="${2:-}"
    echo "-----------------------------------------------------"
    echo ">> $script"
    echo "-----------------------------------------------------"
    python "$EXPTS_DIR/$script" $extra_args && echo "[OK]" || echo "[WARN] exited with error"
    echo ""
}

# ── Run plots ─────────────────────────────────────────────────────────────────
# IC embeddings: PCA + confusion matrix + R² bar
run_plot plot_ic_embeddings.py

# CI embeddings: PCA + confusion matrix (time-averaged controller inputs)
run_plot plot_ci_embeddings.py

# Logistic-regression classification confusion matrix
run_plot plot_classification_cm.py "--device $DEVICE"

# Per-trial and per-condition reconstruction R²
run_plot plot_training_r2_expts.py "--device $DEVICE"

# Cross-condition generalisation R² heatmap
run_plot plot_generalization_expts.py "--device $DEVICE"

# IC perturbation experiment
run_plot plot_perturbation_expts.py "--device $DEVICE"

echo "====================================================="
echo "All plots complete for dataset: $DATASET"
echo "====================================================="
