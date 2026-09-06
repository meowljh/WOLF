#!/usr/bin/env bash
# Evaluate trained diffuser in clean environment — fetch_pick_and_place
# Usage: bash scripts/fetch_pick_and_place/eval_diffuser.sh [ddpm|ddpm_det|flow_matching|igso3]
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}
VARIANT=${1:-ddpm}

python -m src.diffuser.eval_diffuser \
    --task        fetch_pick_and_place \
    --checkpoint  "$ARTIFACT_ROOT/Fetch/fetch_pick_and_place/diffuser/$VARIANT/best.pt" \
    --episodes    50 \
    --save_gif
