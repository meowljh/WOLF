#!/usr/bin/env bash
# Train DDPG+HER expert policy — FetchReach
#
# Easiest Fetch task: 3-DoF end-effector positioning only.
# DDPG+HER+sparse: Plappert 2018 original setting.
# Expected: success_rate >= 0.95 by 200K steps.
#
# Usage: bash scripts/Fetch/fetch_reach/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_expert \
    --task fetch_reach \
    --algo ddpg \
    --reward_type sparse \
    --total_timesteps 500000 \
    --gradient_steps 1 \
    --warmup_steps 2000 \
    --n_sampled_goals 4 \
    --eval_freq 10000 \
    --eval_episodes 20 \
    --save_freq 100000 \
    --save_gif \
    --early_stop_patience 5 \
    --early_stop_min_delta 0.02 \
    --early_stop_min_success_rate 0.90 \
    --seed 0
