#!/usr/bin/env bash
# Collect diffuser training dataset — Ant
# Run AFTER train.sh has converged (mean_return >= 4000 in eval output).
# Usage: bash scripts/ant_walk/collect.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}

python -m src.data_collection.collect_locomotion_dataset \
    --task               ant_walk \
    --expert_checkpoint  "$ARTIFACT_ROOT/ant_walk/expert_policy/sac_best.pt" \
    --episodes           10000 \
    --reward_threshold   4000

echo ""
echo "Visualising 10 sample episodes..."
python -m src.data_collection.visualize_dataset \
    --task       ant_walk \
    --n_episodes 10
