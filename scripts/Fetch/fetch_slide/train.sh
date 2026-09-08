#!/usr/bin/env bash
# Train TQC+HER expert policy — FetchSlide
#
# Hard Fetch task: puck slides on frictionless table, must hit at correct angle.
# TQC+HER+sparse: distributional critics + top-d truncation handle
# the overestimation problem inherent in sliding dynamics.
# Expected: success_rate >= 0.65 by 3M steps.
#
# Usage: bash scripts/Fetch/fetch_slide/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_expert \
    --task fetch_slide \
    --algo tqc \
    --reward_type sparse \
    --total_timesteps 3000000 \
    --gradient_steps 1 \
    --warmup_steps 5000 \
    --n_sampled_goals 16 \
    --gamma 0.95 \
    --tau 0.005 \
    --eval_freq 10000 \
    --eval_episodes 20 \
    --save_freq 250000 \
    --save_gif \
    --early_stop_patience 10 \
    --early_stop_min_delta 0.02 \
    --early_stop_min_success_rate 0.70 \
    --seed 0
