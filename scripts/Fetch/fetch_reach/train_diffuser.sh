#!/usr/bin/env bash
# Train diffuser for FetchReach.
#
# Run AFTER collect.sh has produced the dataset.
# Usage: bash scripts/fetch_reach/train_diffuser.sh [ddpm|flow_matching|igso3] [cross]
#
# variant ddpm          Baseline flat DDPM  (Euclidean, all tasks)
# variant flow_matching Variant B: FM + slerp  (SO(3) trivially Euclidean here)
# variant igso3         Variant A: SM + geometric noise  (same as ddpm here)
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}
VARIANT=${1:-ddpm}
CROSS_ATTN_FLAG=(); [[ "${2:-}" == "cross" ]] && CROSS_ATTN_FLAG=(--use_cross_attn)

python -m src.diffuser.train_diffuser \
    --dataset          "$ARTIFACT_ROOT/Fetch/fetch_reach/dataset/diffuser_train.h5" \
    --task             fetch_reach \
    --variant          "$VARIANT" \
    --config           src/configs/diffuser/default.yaml \
    --horizon          16 \
    --num_epochs       100 \
    --save_freq        10 \
    --eval_freq        20 \
    --eval_episodes    10 \
    --eval_ddpm_steps  50 \
    --eval_k_exec      8 \
    "${CROSS_ATTN_FLAG[@]}"
