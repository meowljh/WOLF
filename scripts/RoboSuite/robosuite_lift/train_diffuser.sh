#!/usr/bin/env bash
# Train DDPM diffuser — RoboSuite Lift
#
# Requires: artifacts/RoboSuite/robosuite_lift/dataset/diffuser_train.h5
#
# Usage: bash scripts/RoboSuite/robosuite_lift/train_diffuser.sh [ddpm|flow_matching] [cross]
set -euo pipefail
cd "$(dirname "$0")/../../.."

VARIANT="${1:-ddpm}"
ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}
CROSS_ATTN_FLAG=(); [[ "${2:-}" == "cross" ]] && CROSS_ATTN_FLAG=(--use_cross_attn)

python -m src.diffuser.train_diffuser \
    --dataset          "$ARTIFACT_ROOT/RoboSuite/robosuite_lift/dataset/diffuser_train.h5" \
    --task             robosuite_lift \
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
