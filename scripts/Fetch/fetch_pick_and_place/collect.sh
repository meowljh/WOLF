#!/usr/bin/env bash
# Collect diffuser training dataset — FetchPickAndPlace
# Run AFTER train.sh has converged (success_rate >= 0.75)
# Episodes stop at first is_success=True (break-at-success).
# Episodes shorter than H=8 (lucky spawns) are discarded automatically.
# Usage: bash scripts/Fetch/fetch_pick_and_place/collect.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}

python -m src.data_collection.collect_diffuser_dataset \
    --task fetch_pick_and_place \
    --expert_checkpoint "$ARTIFACT_ROOT/Fetch/fetch_pick_and_place/expert_policy/sac_best.pt" \
    --episodes 35000

python -m src.data_collection.visualize_dataset \
    --task fetch_pick_and_place \
    --n_episodes 50
