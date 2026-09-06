#!/usr/bin/env bash
# Collect diffuser training dataset — RoboSuite Lift
#
# Rolls out the converged SAC expert and writes successful episodes to HDF5.
# Requires: artifacts/RoboSuite/robosuite_lift/expert_policy/sac_best.pt
#
# Usage: bash scripts/RoboSuite/robosuite_lift/collect.sh [checkpoint_path]
set -euo pipefail
cd "$(dirname "$0")/../../.."

CKPT="${1:-artifacts/RoboSuite/robosuite_lift/expert_policy/sac_best.pt}"

python -m src.data_collection.collect_diffuser_dataset \
    --task robosuite_lift \
    --expert_checkpoint "$CKPT" \
    --episodes 10000
