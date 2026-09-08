#!/usr/bin/env bash
# Train diffuser for HalfCheetah.
#
# Run AFTER collect.sh has produced the dataset.
# Usage: bash scripts/half_cheetah/train_diffuser.sh [ddpm|flow_matching|igso3] [cross]
#
# HalfCheetah obs_dim=17, action_dim=6.
# Horizon 32: ~1.28 sec of high-speed locomotion (4 frame_skip × 32 × 0.01 s).
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}
VARIANT=${1:-ddpm}
CROSS_ATTN_FLAG=(); [[ "${2:-}" == "cross" ]] && CROSS_ATTN_FLAG=(--use_cross_attn)

python -m src.diffuser.train_diffuser \
    --dataset          "$ARTIFACT_ROOT/half_cheetah/dataset/diffuser_train.h5" \
    --task             half_cheetah \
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
