#!/usr/bin/env bash
# Train diffuser for FetchSlide.
#
# Run AFTER collect.sh has produced the dataset.
# FetchSlide uses a dense-reward SAC policy; dataset quality may be slightly
# lower than other Fetch tasks.  200 epochs with early-exit via best.pt.
#
# Usage: bash scripts/fetch_slide/train_diffuser.sh [ddpm|flow_matching|igso3] [cross]
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}
VARIANT=${1:-ddpm}
CROSS_ATTN_FLAG=(); [[ "${2:-}" == "cross" ]] && CROSS_ATTN_FLAG=(--use_cross_attn)

python -m src.diffuser.train_diffuser \
    --dataset          "$ARTIFACT_ROOT/Fetch/fetch_slide/dataset/diffuser_train.h5" \
    --task             fetch_slide \
    --variant          "$VARIANT" \
    --config           src/configs/diffuser/default.yaml \
    --num_epochs       200 \
    --save_freq        10 \
    --eval_freq        20 \
    --eval_episodes    10 \
    --eval_ddpm_steps  50 \
    --eval_k_exec      16 \
    "${CROSS_ATTN_FLAG[@]}"
