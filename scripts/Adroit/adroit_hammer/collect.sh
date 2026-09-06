#!/usr/bin/env bash
# Collect diffuser training dataset — Adroit Hammer
# Usage: bash scripts/adroit_hammer/collect.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}

python -m src.data_collection.collect_diffuser_dataset \
    --task adroit_hammer \
    --expert_checkpoint "$ARTIFACT_ROOT/adroit_hammer/expert_policy/sac_her_final.pt" \
    --episodes 15000
