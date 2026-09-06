#!/usr/bin/env bash
# Evaluate a trained FetchPickAndPlace diffuser on a Robust-Gymnasium disruption grid.
#
# Usage: bash scripts/fetch_pick_and_place/test_diffuser.sh [ddpm|flow_matching|igso3]
#
# Prerequisite: train_diffuser.sh must have completed for the chosen variant.
# Output: artifacts/fetch_pick_and_place/evaluation/<variant>/disruption_results.csv
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}
VARIANT=${1:-ddpm}

python -m src.diffuser.test_diffuser \
    --task      fetch_pick_and_place \
    --variant   "$VARIANT" \
    --checkpoint "$ARTIFACT_ROOT/Fetch/fetch_pick_and_place/diffuser/$VARIANT/best.pt" \
    --episodes  20 \
    --guidance_w        0.0 \
    --pid_kp            1.0 \
    --pid_ki            0.0 \
    --pid_kd            0.0 \
    --pid_integral_clamp 1.0 \
    --kd_d              0.0 \
    --ki_d              0.0 \
    --integral_clamp_d  1.0 \
    --disruption_types state action dynamics \
    --sigmas 0.0 0.05 0.1 0.2 0.5 \
    --save_gif \
    --seed 0
