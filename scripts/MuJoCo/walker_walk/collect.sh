#!/usr/bin/env bash
# Collect diffuser training dataset — Walker2d
# Run AFTER train.sh has converged (mean_return >= 3000 in eval output).
# Usage: bash scripts/walker_walk/collect.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}

python -m src.data_collection.collect_locomotion_dataset \
    --task               walker_walk \
    --expert_checkpoint  "$ARTIFACT_ROOT/walker_walk/expert_policy/sac_best.pt" \
    --episodes           10000 \
    --reward_threshold   3000

echo ""
echo "Visualising 10 sample episodes..."
python -m src.data_collection.visualize_dataset \
    --task       walker_walk \
    --n_episodes 10
