#!/usr/bin/env bash
# Train SAC expert policy — Adroit Door (non-GoalEnv, dense reward)
# Usage: bash scripts/adroit_door/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_sac_her \
    --task adroit_door \
    --policy_type gmm \
    --total_timesteps 1000000 \
    --gradient_steps 5 \
    --warmup_steps 5000 \
    --eval_freq 10000 \
    --eval_episodes 20 \
    --save_freq 100000 \
    --seed 0
# Non-GoalEnv: uses plain ReplayBuffer (no HER)
