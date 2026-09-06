#!/usr/bin/env bash
# Collect diffuser training dataset — Franka Kitchen
# Usage: bash scripts/franka_kitchen/collect.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}

python -m src.data_collection.collect_diffuser_dataset \
    --task franka_kitchen \
    --expert_checkpoint "$ARTIFACT_ROOT/franka_kitchen/expert_policy/sac_her_final.pt" \
    --episodes 20000
