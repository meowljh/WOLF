#!/usr/bin/env bash
# Collect diffuser training dataset — Hopper
# Run AFTER train.sh has converged (mean_return >= 2000 in eval output).
# Usage: bash scripts/hopper_walk/collect.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}

"D:/miniconda3/envs/wolf/python.exe" -m src.data_collection.collect_locomotion_dataset \
    --task               hopper_walk \
    --expert_checkpoint  "$ARTIFACT_ROOT/MuJoCo/hopper_walk/expert_policy/best.pt" \
    --n_success          5000 \
    --episodes           25000 \
    --reward_threshold   2000
# Deterministic rollout (default) for clean training signal.
# ~8000 episodes expected at typical 80%+ success rate above threshold.

echo ""
echo "Visualising 10 sample episodes..."
"D:/miniconda3/envs/wolf/python.exe" -m src.data_collection.visualize_dataset \
    --task       hopper_walk \
    --n_episodes 10
