#!/usr/bin/env bash
# Evaluate DDPM diffuser with/without guidance — RoboSuite Lift
#
# Usage:
#   bash scripts/RoboSuite/robosuite_lift/test_diffuser.sh          # w=0 (unguided)
#   bash scripts/RoboSuite/robosuite_lift/test_diffuser.sh 0.3       # w=0.3 (guided)
set -euo pipefail
cd "$(dirname "$0")/../../.."

W="${1:-0.0}"
VARIANT="${2:-ddpm}"
ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}

python -m src.diffuser.test_diffuser \
    --task                robosuite_lift \
    --variant             "$VARIANT" \
    --checkpoint          "$ARTIFACT_ROOT/RoboSuite/robosuite_lift/diffuser/$VARIANT/best.pt" \
    --guidance_w          "$W" \
    --episodes            20 \
    --warm_start_tau      0 \
    --num_inference_steps 50 \
    --k_exec              8
