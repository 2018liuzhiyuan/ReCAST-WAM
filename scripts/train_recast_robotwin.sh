#!/usr/bin/env bash
set -euo pipefail

# Launch ReCAST-WAM training on FastWAM (RoboTwin 2.0 Clean-50).
# Configure paths via environment variables or Hydra CLI overrides:
#   RECAST_ROBOTWIN_DATA_DIR    Path to RoboTwin LeRobot dataset (default: ./data/robotwin2.0)
#   RECAST_ROBOTWIN_NORM_STATS  Path to dataset_stats.json (default: ./data/robotwin2.0/dataset_stats.json)
#   RECAST_TEXT_CACHE_DIR       Path to T5 text embedding cache (default: ./data/text_embeds_cache/robotwin)
#   RECAST_OUTPUT_DIR           Output directory (default: ./runs/recast_fastwam_robotwin)
#   NUM_GPUS                    Number of GPUs per node (default: 8)

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RECAST_ROBOTWIN_DATA_DIR="${RECAST_ROBOTWIN_DATA_DIR:-${REPO_ROOT}/data/robotwin2.0}"
export RECAST_ROBOTWIN_NORM_STATS="${RECAST_ROBOTWIN_NORM_STATS:-${REPO_ROOT}/data/robotwin2.0/dataset_stats.json}"
export RECAST_TEXT_CACHE_DIR="${RECAST_TEXT_CACHE_DIR:-${REPO_ROOT}/data/text_embeds_cache/robotwin}"
export RECAST_OUTPUT_DIR="${RECAST_OUTPUT_DIR:-${REPO_ROOT}/runs/recast_fastwam_robotwin}"
NUM_GPUS="${NUM_GPUS:-8}"

cd "${REPO_ROOT}"
exec accelerate launch \
  --num_processes "${NUM_GPUS}" \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  scripts/train.py \
  task=robotwin_recast \
  "$@"
