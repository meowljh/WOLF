#!/usr/bin/env bash
# Train diffuser for Hopper.
#
# Run AFTER collect.sh has produced the dataset.
# Usage: bash scripts/hopper_walk/train_diffuser.sh [ddpm|flow_matching|igso3] [cross]
#
# Hopper obs_dim=11, action_dim=3.
# Longer horizon (32) captures full gait cycle (~1 sec at 25 Hz effective).
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}
VARIANT=${1:-ddpm}
CROSS_ATTN_FLAG=(); [[ "${2:-}" == "cross" ]] && CROSS_ATTN_FLAG=(--use_cross_attn)

"D:/miniconda3/envs/wolf/python.exe" -m src.diffuser.train_diffuser \
    --dataset          "$ARTIFACT_ROOT/MuJoCo/hopper_walk/dataset/diffuser_train.h5" \
    --task             hopper_walk \
    --variant          "$VARIANT" \
    --config           src/configs/diffuser/default.yaml \
    --horizon          32 \
    --num_epochs       100 \
    --save_freq        10 \
    --eval_freq        10 \
    --eval_episodes    10 \
    --eval_ddpm_steps  50 \
    --eval_k_exec      8 \
    --max_windows_per_epoch 500000 \
    --delta_q \
    "${CROSS_ATTN_FLAG[@]}"
