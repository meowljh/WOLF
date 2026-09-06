#!/usr/bin/env bash
# Collect diffuser training dataset — Shadow Hand ManipulatePen
# Usage: bash scripts/shadow_manipulate_pen/collect.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}

python -m src.data_collection.collect_diffuser_dataset \
    --task shadow_manipulate_pen \
    --expert_checkpoint "$ARTIFACT_ROOT/shadow_manipulate_pen/expert_policy/sac_her_final.pt" \
    --episodes 40000
# Higher raw episode count: pen task has lower success rate
