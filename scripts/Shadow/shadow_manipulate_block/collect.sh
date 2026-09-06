#!/usr/bin/env bash
# Collect diffuser training dataset — Shadow Hand ManipulateBlock
# Run AFTER train.sh (success_rate >= 0.50 acceptable for dexterous tasks)
# Usage: bash scripts/shadow_manipulate_block/collect.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}

python -m src.data_collection.collect_diffuser_dataset \
    --task shadow_manipulate_block \
    --expert_checkpoint "$ARTIFACT_ROOT/shadow_manipulate_block/expert_policy/sac_her_final.pt" \
    --episodes 30000
# Collect more raw episodes to compensate for lower success rate
