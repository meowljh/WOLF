#!/usr/bin/env bash
# Collect diffuser training dataset — Shadow HandReach
# Usage: bash scripts/shadow_reach/collect.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}

python -m src.data_collection.collect_diffuser_dataset \
    --task shadow_reach \
    --expert_checkpoint "$ARTIFACT_ROOT/shadow_reach/expert_policy/sac_her_final.pt" \
    --episodes 20000
