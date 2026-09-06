#!/usr/bin/env bash
# Collect diffuser training dataset — Adroit Relocate
# Usage: bash scripts/adroit_relocate/collect.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}

python -m src.data_collection.collect_diffuser_dataset \
    --task adroit_relocate \
    --expert_checkpoint "$ARTIFACT_ROOT/adroit_relocate/expert_policy/sac_her_final.pt" \
    --episodes 20000
