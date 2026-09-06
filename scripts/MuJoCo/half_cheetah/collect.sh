#!/usr/bin/env bash
# Collect diffuser training dataset — HalfCheetah
# Run AFTER train.sh has converged (mean_return >= 6000 in eval output).
# Usage: bash scripts/half_cheetah/collect.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}

python -m src.data_collection.collect_locomotion_dataset \
    --task               half_cheetah \
    --expert_checkpoint  "$ARTIFACT_ROOT/half_cheetah/expert_policy/sac_best.pt" \
    --episodes           10000 \
    --reward_threshold   6000

echo ""
echo "Visualising 10 sample episodes..."
python -m src.data_collection.visualize_dataset \
    --task       half_cheetah \
    --n_episodes 10
