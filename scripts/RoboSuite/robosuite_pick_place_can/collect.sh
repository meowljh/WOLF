#!/usr/bin/env bash
# Collect diffuser training dataset — RoboSuite PickPlaceCan
#
# Usage: bash scripts/RoboSuite/robosuite_pick_place_can/collect.sh [checkpoint_path]
set -euo pipefail
cd "$(dirname "$0")/../../.."

CKPT="${1:-artifacts/RoboSuite/robosuite_pick_place_can/expert_policy/sac_best.pt}"

python -m src.data_collection.collect_diffuser_dataset \
    --task robosuite_pick_place_can \
    --expert_checkpoint "$CKPT" \
    --episodes 10000
