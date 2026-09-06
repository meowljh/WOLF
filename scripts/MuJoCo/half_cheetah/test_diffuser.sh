#!/usr/bin/env bash
# Disruption sweep evaluation — HalfCheetah (all guidance conditions).
#
# Usage:
#   bash scripts/half_cheetah/test_diffuser.sh              # unguided (w=0)
#   bash scripts/half_cheetah/test_diffuser.sh 0.3          # guided   (w=0.3)
#   bash scripts/half_cheetah/test_diffuser.sh 0.3 flow_matching
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}
W=${1:-0.0}
VARIANT=${2:-ddpm}

python -m src.diffuser.test_diffuser \
    --task                half_cheetah \
    --variant             "$VARIANT" \
    --checkpoint          "$ARTIFACT_ROOT/half_cheetah/diffuser/$VARIANT/best.pt" \
    --sweep_yaml          src/configs/disruption_sweeps/half_cheetah.yaml \
    --guidance_w          "$W" \
    --episodes            20 \
    --warm_start_tau      300 \
    --num_inference_steps 50 \
    --k_exec              16 \
    --save_gif \
    --rich_gif
