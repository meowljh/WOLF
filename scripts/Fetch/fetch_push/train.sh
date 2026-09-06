#!/usr/bin/env bash
# Train SAC+HER expert policy — FetchPush
#
# Medium difficulty: gripper must contact and push block to 2D table target.
# gradient_steps=2 recommended — block contact makes reward sparser than Reach.
#
# early_stop_min_success_rate=0.95: stop only when policy is near-optimal.
# sac_best.pt saves the highest-sr checkpoint automatically for data collection.
#
# Expected: success_rate >= 0.95 by 500K–800K steps.
#
# Usage: bash scripts/fetch_push/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_sac_her \
    --task fetch_push \
    --policy_type gaussian \
    --total_timesteps 1000000 \
    --gradient_steps 2 \
    --warmup_steps 5000 \
    --n_sampled_goals 8 \
    --eval_freq 10000 \
    --eval_episodes 20 \
    --save_freq 100000 \
    --save_gif \
    --early_stop_patience 5 \
    --early_stop_min_delta 0.01 \
    --early_stop_min_success_rate 0.95 \
    --seed 0
