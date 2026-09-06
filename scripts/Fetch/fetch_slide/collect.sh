#!/usr/bin/env bash
# Collect diffuser training dataset — FetchSlide
# Run AFTER train.sh has converged (success_rate >= 0.80)
# Usage: bash scripts/fetch_slide/collect.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}

python -m src.data_collection.collect_diffuser_dataset \
    --task fetch_slide \
    --expert_checkpoint "$ARTIFACT_ROOT/Fetch/fetch_slide/expert_policy/sac_best.pt" \
    --episodes 20000
