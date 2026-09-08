#!/usr/bin/env bash
# Train diffuser for Ant.
#
# Run AFTER collect.sh has produced the dataset.
# Usage: bash scripts/ant_walk/train_diffuser.sh [ddpm|flow_matching|igso3] [cross]
#
# Ant obs_dim=27, action_dim=8.  Horizon 32 (same as other locomotion tasks).
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}
VARIANT=${1:-ddpm}
CROSS_ATTN_FLAG=(); [[ "${2:-}" == "cross" ]] && CROSS_ATTN_FLAG=(--use_cross_attn)

python -m src.diffuser.train_diffuser \
    --dataset          "$ARTIFACT_ROOT/ant_walk/dataset/diffuser_train.h5" \
    --task             ant_walk \
    --variant          "$VARIANT" \
    --config           src/configs/diffuser/default.yaml \
    --horizon          32 \
    --num_epochs       100 \
    --save_freq        10 \
    --eval_freq        20 \
    --eval_episodes    10 \
    --eval_ddpm_steps  50 \
    --eval_k_exec      8 \
    --max_windows_per_epoch 500000 \
    --delta_q \
    "${CROSS_ATTN_FLAG[@]}"
