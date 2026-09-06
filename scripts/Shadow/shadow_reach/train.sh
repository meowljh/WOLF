#!/usr/bin/env bash
# Train SAC+HER expert policy — Shadow HandReach
# Similar to FetchReach in difficulty; all-fingertip GoalEnv
# Usage: bash scripts/shadow_reach/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_sac_her \
    --task shadow_reach \
    --policy_type gmm \
    --total_timesteps 1000000 \
    --gradient_steps 5 \
    --warmup_steps 5000 \
    --eval_freq 10000 \
    --eval_episodes 20 \
    --save_freq 100000 \
    --seed 0
