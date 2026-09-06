#!/usr/bin/env bash
# Disruption sweep evaluation for fetch_reach (all 4 guidance conditions).
#
# Usage:
#   bash scripts/fetch_reach/test_diffuser.sh                  # unguided (w=0)
#   bash scripts/fetch_reach/test_diffuser.sh 0.3              # guided   (w=0.3)
#   bash scripts/fetch_reach/test_diffuser.sh 0.3 flow_matching # FM variant
#
# Conditions (1)+(2) run against the same ddpm checkpoint:
#   Condition 1 — no guidance:         w=0.0  (run with default args)
#   Condition 2 — Euclidean guidance:  w>0.0  (e.g. w=0.3)
#   Condition 3 — Euclidean + SO(3):   identical to (2) for FetchReach (all-Euclidean)
#   Condition 4 — Flow Matching + SO3: --variant flow_matching, requires separate checkpoint
set -euo pipefail
cd "$(dirname "$0")/../../.."

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}
W=${1:-0.0}
VARIANT=${2:-ddpm}

python -m src.diffuser.test_diffuser \
    --task        fetch_reach \
    --variant     "$VARIANT" \
    --checkpoint  "$ARTIFACT_ROOT/Fetch/fetch_reach/diffuser/$VARIANT/best.pt" \
    --sweep_yaml  src/configs/disruption_sweeps/fetch_reach.yaml \
    --guidance_w  "$W" \
    --episodes    20 \
    --save_gif \
    --rich_gif
