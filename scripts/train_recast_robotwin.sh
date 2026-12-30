#!/usr/bin/env bash
set -euo pipefail

# Launch ReCAST-WAM training on OpenWAM (RoboTwin 2.0 Clean-50).
# Configure paths via environment variables or Hydra CLI overrides:
#   RECAST_ROBOTWIN_DATA_DIR  Path to RoboTwin 2.0 dataset root (default: ./data/robotwin)
#   RECAST_OUTPUT_DIR         Checkpoint output directory (default: ./outputs/recast_openwam_robotwin)
#   NUM_GPUS                  Number of GPUs per node (default: 8)

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RECAST_ROBOTWIN_DATA_DIR="${RECAST_ROBOTWIN_DATA_DIR:-${REPO_ROOT}/data/robotwin}"
export RECAST_OUTPUT_DIR="${RECAST_OUTPUT_DIR:-${REPO_ROOT}/outputs/recast_openwam_robotwin}"
NUM_GPUS="${NUM_GPUS:-8}"

cd "${REPO_ROOT}"
exec torchrun --standalone --nproc_per_node="${NUM_GPUS}" scripts/train.py   --config-name recast_robotwin   "$@"
