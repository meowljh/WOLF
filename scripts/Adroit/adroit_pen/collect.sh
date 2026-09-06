#!/usr/bin/env bash
# Collect diffuser training dataset — Adroit Pen
# Usage: bash scripts/adroit_pen/collect.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}

python -m src.data_collection.collect_diffuser_dataset \
    --task adroit_pen \
    --expert_checkpoint "$ARTIFACT_ROOT/adroit_pen/expert_policy/sac_her_final.pt" \
    --episodes 20000
