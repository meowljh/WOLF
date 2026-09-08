#!/usr/bin/env bash
# Train diffuser for FetchPickAndPlace (horizon=8, break-at-success dataset).
# Usage: bash scripts/Fetch/fetch_pick_and_place/train_diffuser.sh [ddpm|flow_matching|igso3] [cross]
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}
VARIANT=${1:-ddpm}
CROSS_ATTN_FLAG=(); [[ "${2:-}" == "cross" ]] && CROSS_ATTN_FLAG=(--use_cross_attn)

python -m src.diffuser.train_diffuser \
    --dataset          "$ARTIFACT_ROOT/Fetch/fetch_pick_and_place/dataset/diffuser_train.h5" \
    --task             fetch_pick_and_place \
    --variant          "$VARIANT" \
    --config           src/configs/diffuser/fetch.yaml \
    --num_epochs       300 \
    --save_freq        10 \
    --eval_freq        20 \
    --eval_episodes    10 \
    --eval_ddpm_steps  50 \
    --eval_k_exec      4 \
    "${CROSS_ATTN_FLAG[@]}"
