#!/usr/bin/env bash
# Train SAC expert policy — Adroit Pen (non-GoalEnv, dense reward)
# Harder than Door/Hammer: requires precise orientation control
# Usage: bash scripts/adroit_pen/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_sac_her \
    --task adroit_pen \
    --policy_type gmm \
    --total_timesteps 2000000 \
    --gradient_steps 10 \
    --warmup_steps 10000 \
    --eval_freq 10000 \
    --eval_episodes 20 \
    --save_freq 200000 \
    --seed 0
