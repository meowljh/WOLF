#!/usr/bin/env bash
# Train TQC+HER expert policy — FetchPickAndPlace
#
# Hardest Fetch task: pick up block and place at 3D air target.
# TQC+HER+sparse: distributional critics reduce overestimation bias,
# enabling stable learning from sparse rewards on long-horizon tasks.
# Expected: success_rate >= 0.75 by 2M steps.
#
# Usage: bash scripts/Fetch/fetch_pick_and_place/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_expert \
    --task fetch_pick_and_place \
    --algo tqc \
    --reward_type sparse \
    --total_timesteps 2000000 \
    --gradient_steps 1 \
    --warmup_steps 5000 \
    --n_sampled_goals 8 \
    --gamma 0.95 \
    --tau 0.05 \
    --eval_freq 10000 \
    --eval_episodes 20 \
    --save_freq 200000 \
    --save_gif \
    --early_stop_patience 5 \
    --early_stop_min_delta 0.01 \
    --early_stop_min_success_rate 0.80 \
    --seed 0
