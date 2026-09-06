#!/usr/bin/env bash
# Collect diffuser training dataset — FetchPush
# Run AFTER train.sh has converged (success_rate >= 0.80)
# Episodes stop at first is_success=True (break-at-success).
# Episodes shorter than H=8 (lucky spawns) are discarded automatically.
# Usage: bash scripts/Fetch/fetch_push/collect.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}

python -m src.data_collection.collect_diffuser_dataset \
    --task fetch_push \
    --expert_checkpoint "$ARTIFACT_ROOT/Fetch/fetch_push/expert_policy/sac_best.pt" \
    --episodes 30000

python -m src.data_collection.visualize_dataset \
    --task fetch_push \
    --n_episodes 50
