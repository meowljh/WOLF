#!/usr/bin/env bash
# Train SAC+HER expert policies for all 4 Fetch tasks sequentially,
# then collect diffuser datasets for each.
#
# fetch_reach is trained first (fastest), then push → slide → pick_and_place.
# Each task collects data immediately after its policy converges.
#
# Usage (from D:/WOLF/):
#   conda activate wolf
#   bash scripts/fetch_train_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

run() {
    local label="$1"; shift
    echo ""
    echo "════════════════════════════════════════════════════════"
    echo "  $label"
    echo "════════════════════════════════════════════════════════"
    "$@"
}

run "TRAIN  fetch_reach"          bash scripts/Fetch/fetch_reach/train.sh
run "COLLECT fetch_reach"         bash scripts/Fetch/fetch_reach/collect.sh

run "TRAIN  fetch_push"           bash scripts/Fetch/fetch_push/train.sh
run "COLLECT fetch_push"          bash scripts/Fetch/fetch_push/collect.sh

run "TRAIN  fetch_slide"          bash scripts/Fetch/fetch_slide/train.sh
run "COLLECT fetch_slide"         bash scripts/Fetch/fetch_slide/collect.sh

run "TRAIN  fetch_pick_and_place" bash scripts/Fetch/fetch_pick_and_place/train.sh
run "COLLECT fetch_pick_and_place" bash scripts/Fetch/fetch_pick_and_place/collect.sh

echo ""
echo "════════════════════════════════════════════════════════"
echo "  All 4 Fetch tasks complete."
echo "  Datasets: artifacts/<task>/dataset/diffuser_train.h5"
echo "════════════════════════════════════════════════════════"
