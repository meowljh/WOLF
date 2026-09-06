#!/usr/bin/env bash
# Train SAC+HER expert policy — Franka Kitchen
# Multi-task GoalEnv: binary task-completion goal vector
# Usage: bash scripts/franka_kitchen/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_sac_her \
    --task franka_kitchen \
    --policy_type gmm \
    --total_timesteps 2000000 \
    --gradient_steps 10 \
    --warmup_steps 10000 \
    --eval_freq 20000 \
    --eval_episodes 20 \
    --save_freq 200000 \
    --seed 0
