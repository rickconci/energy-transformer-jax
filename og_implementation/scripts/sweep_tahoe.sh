#!/usr/bin/env bash
# Sweep over learning rate, batch size, and architecture for Tahoe training.
# Runs one job after another; logs and checkpoints go under tahoe_data_dir (see train_tahoe.py).
#
# Usage:
#   ./scripts/sweep_tahoe.sh
#   NUM_EPOCHS=20 ./scripts/sweep_tahoe.sh   # shorter run for testing
#
# Requires: TAHOE_DATA_DIR in .env or set below.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

# Data dir (override with env or .env)
DATA_DIR="${TAHOE_DATA_DIR:-/lotterlab/datasets/VCC/tahoe100M/h5ad}"
# Base workdir (relative to data dir parent); arch suffix is added automatically
WORKDIR_BASE="llogs/tahoe/sweep"
# Epochs per run (override with env for quick tests)
NUM_EPOCHS="${NUM_EPOCHS:-500}"
LOG_EVERY=50
N_REPEATS=20
USE_WANDB="--use_wandb"

# --- Learning rates ---
LRS=(1e-4 5e-4 1e-3)

# --- Batch sizes ---
BATCH_SIZES=(32 64)

# --- Architectures: "tokdim nheads depth n_gene_modules"
ARCHS=(
  "8 4 4 100"
  "8 4 6 100"
  "16 4 4 100"
)

echo "========================================"
echo "Tahoe sweep: lr × batch_size × arch"
echo "  DATA_DIR=$DATA_DIR"
echo "  WORKDIR_BASE=$WORKDIR_BASE"
echo "  NUM_EPOCHS=$NUM_EPOCHS"
echo "  LRs: ${LRS[*]}"
echo "  Batch sizes: ${BATCH_SIZES[*]}"
echo "  Architectures: ${#ARCHS[@]}"
echo "  Total runs: $((${#LRS[@]} * ${#BATCH_SIZES[@]} * ${#ARCHS[@]}))"
echo "========================================"

run_count=0
for lr in "${LRS[@]}"; do
  for bs in "${BATCH_SIZES[@]}"; do
    for arch in "${ARCHS[@]}"; do
      read -r tokdim nheads depth n_gene_modules <<< "$arch"
      run_count=$((run_count + 1))
      workdir="${WORKDIR_BASE}/lr${lr}_bs${bs}"
      run_name="lr${lr}_bs${bs}_t${tokdim}_h${nheads}_d${depth}_g${n_gene_modules}"

      echo ""
      echo "=============================================="
      echo "Run $run_count: $run_name"
      echo "=============================================="
      uv run python scripts/train_tahoe.py "$workdir" \
        --tahoe_data_dir "$DATA_DIR" \
        --debug False \
        --tokdim "$tokdim" --nheads "$nheads" --depth "$depth" \
        --n_gene_modules "$n_gene_modules" \
        --tahoe_batch_size "$bs" \
        --n_repeats "$N_REPEATS" \
        --lr_peak_value "$lr" \
        --num_epochs "$NUM_EPOCHS" \
        --log_every_steps "$LOG_EVERY" \
        --wandb_run_name "$run_name" \
        $USE_WANDB
    done
  done
done

echo ""
echo "Sweep finished: $run_count runs."
