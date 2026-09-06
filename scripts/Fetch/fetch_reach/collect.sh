#!/usr/bin/env bash
# Collect diffuser training dataset — FetchReach
# Run AFTER train.sh has converged (success_rate >= 0.80 in eval output)
# Usage: bash scripts/fetch_reach/collect.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}

python -m src.data_collection.collect_diffuser_dataset \
    --task fetch_reach \
    --expert_checkpoint "$ARTIFACT_ROOT/Fetch/fetch_reach/expert_policy/sac_best.pt" \
    --episodes 20000
# stochastic rollout (default) for multi-modal coverage
# ~16000 successful episodes expected at 80% success rate
