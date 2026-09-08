#!/usr/bin/env bash
# Disruption sweep evaluation for fetch_reach (all guidance + correction conditions).
#
# Usage:
#   bash scripts/Fetch/fetch_reach/test_diffuser.sh                        # unguided, no correction
#   bash scripts/Fetch/fetch_reach/test_diffuser.sh 0.3                    # guided   (w=0.3)
#   bash scripts/Fetch/fetch_reach/test_diffuser.sh 0.3 ddpm               # explicit variant
#   bash scripts/Fetch/fetch_reach/test_diffuser.sh 0.3 ddpm lora          # + LoRA obs correction
#
# --correction_method choices:
#   none  — original behaviour, no obs normalization (default)
#   lora  — online LoRA adaptation triggered by diffusion uncertainty
#
# LoRA tuning knobs (passed as extra args or set below):
#   --lora_rank 8                  low-rank dimension (default 8)
#   --lora_uncertainty_threshold   scalar variance threshold to trigger adapt (default 0.5)
#   --lora_adapt_every 20          check uncertainty every N steps (default 20)
#   --lora_adapt_steps 5           gradient steps per adaptation (default 5)
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}
W=${1:-0.0}
VARIANT=${2:-ddpm}
CORRECTION=${3:-none}

python -m src.diffuser.test_diffuser \
    --task               fetch_reach \
    --variant            "$VARIANT" \
    --checkpoint         "$ARTIFACT_ROOT/Fetch/fetch_reach/diffuser/$VARIANT/best.pt" \
    --sweep_yaml         src/configs/disruption_sweeps/fetch_reach.yaml \
    --guidance_w         "$W" \
    --episodes           20 \
    --correction_method  "$CORRECTION" \
    --save_gif \
    --rich_gif
