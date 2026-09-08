#!/usr/bin/env bash
# Train DDPG+HER expert policy — FetchPush
#
# Medium Fetch task: gripper must contact and push block to table target.
# DDPG+HER+sparse: Plappert 2018 original setting.
# Expected: success_rate >= 0.90 by 800K steps.
#
# Usage: bash scripts/Fetch/fetch_push/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_expert \
    --task fetch_push \
    --algo ddpg \
    --reward_type sparse \
    --total_timesteps 1000000 \
    --gradient_steps 1 \
    --warmup_steps 5000 \
    --n_sampled_goals 8 \
    --eval_freq 10000 \
    --eval_episodes 20 \
    --save_freq 100000 \
    --save_gif \
    --early_stop_patience 5 \
    --early_stop_min_delta 0.01 \
    --early_stop_min_success_rate 0.90 \
    --seed 0
